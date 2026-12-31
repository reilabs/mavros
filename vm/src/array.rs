use std::{
    alloc::{self, Layout},
    ptr,
};

use crate::bytecode::{AllocationType, VM};

#[derive(Debug, Clone, Copy)]
pub struct BoxedLayout(pub u64);

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum DataType {
    PrimArray = 0,
    BoxedArray = 1,
    ADConst = 2,
    ADWitness = 3,
    ADSum = 4,
    ADMulConst = 5,
    RefCell = 6,
}

// BoxedLayout packing scheme:
//
// - Lowest byte is type.
// - Rest is size in words for arrays and for the field-carrying AD nodes, element size (bits 0-2)
//   and refcount bit (bit 3) for ref cells, and unused for `ADWitness`.

impl BoxedLayout {
    fn new_sized(data_type: DataType, size: usize) -> Self {
        assert!(size < (1 << 56));
        Self(data_type as u64 | ((size as u64) << 8))
    }

    fn new(data_type: DataType) -> Self {
        Self(data_type as u64)
    }

    pub fn array(size: usize, ptr_elems: bool) -> Self {
        assert!(size < (1 << 56));
        if ptr_elems {
            Self::new_sized(DataType::BoxedArray, size)
        } else {
            Self::new_sized(DataType::PrimArray, size)
        }
    }

    pub fn ref_cell(elem_size: usize, elem_is_refcounted: bool) -> Self {
        assert!(elem_size < 8);
        Self::new_sized(
            DataType::RefCell,
            (elem_is_refcounted as usize) << 3 | elem_size,
        )
    }

    pub fn ref_cell_elem_size(&self) -> usize {
        (self.0 as usize >> 8) & 0x7
    }

    pub fn ref_cell_elem_is_refcounted(&self) -> bool {
        (self.0 as usize >> 8) & 0x8 != 0
    }

    /// The node's size depends on `F`, so the layout records it for `free`, which runs from
    /// field-independent code.
    pub fn ad_const<F: mavros_artifacts::MavrosField>() -> Self {
        Self::new_sized(DataType::ADConst, size_of::<ADConst<F>>().div_ceil(8))
    }

    pub fn ad_witness() -> Self {
        Self::new(DataType::ADWitness)
    }

    /// Records the node's size, as [`Self::ad_const`] does.
    pub fn mul_const<F: mavros_artifacts::MavrosField>() -> Self {
        Self::new_sized(DataType::ADMulConst, size_of::<ADMulConst<F>>().div_ceil(8))
    }

    /// Records the node's size, as [`Self::ad_const`] does.
    pub fn ad_sum<F: mavros_artifacts::MavrosField>() -> Self {
        Self::new_sized(DataType::ADSum, size_of::<ADSum<F>>().div_ceil(8))
    }

    pub fn data_type(&self) -> DataType {
        let disciminator = self.0 as u8;
        unsafe { std::mem::transmute(disciminator) }
    }

    pub fn array_size(&self) -> usize {
        self.0 as usize >> 8
    }

    pub fn is_boxed_array(&self) -> bool {
        self.data_type() == DataType::BoxedArray
    }

    pub fn is_prim_array(&self) -> bool {
        self.data_type() == DataType::PrimArray
    }

    pub fn underlying_array_size(&self) -> usize {
        let base_byte_size = match self.data_type() {
            DataType::ADWitness => size_of::<ADWitness>(),
            DataType::ADConst
            | DataType::ADMulConst
            | DataType::ADSum
            | DataType::BoxedArray
            | DataType::PrimArray => 8 * self.array_size(),
            DataType::RefCell => 8 * self.ref_cell_elem_size(),
        };
        base_byte_size.div_ceil(8) + 3
    }
}

#[derive(Clone, Copy)]
pub struct ADConst<F> {
    pub value: F,
}

#[derive(Clone, Copy)]
pub struct ADWitness {
    pub index: u64,
}

#[derive(Clone, Copy)]
pub struct ADMulConst<F> {
    pub coeff: F,
    pub value: BoxedValue,
    pub da: F,
    pub db: F,
    pub dc: F,
}

#[derive(Clone, Copy)]
pub struct ADSum<F> {
    pub a: BoxedValue,
    pub b: BoxedValue,
    pub da: F,
    pub db: F,
    pub dc: F,
}

/// The freed blocks of one VM, kept by size so that a run reuses them rather than going back to
/// the system allocator for every value and call frame.
pub(crate) struct BlockPool {
    /// `free[n]` holds blocks of `n` words.
    free: [Vec<*mut u64>; Self::SIZES],
}

impl BlockPool {
    /// Blocks of this many words or more go straight to the system allocator.
    const SIZES: usize = 64;

    pub(crate) fn new() -> Self {
        Self {
            free: std::array::from_fn(|_| vec![]),
        }
    }

    /// A block of `words` words, whose contents are unspecified.
    #[inline(always)]
    pub(crate) fn alloc(&mut self, words: usize) -> *mut u64 {
        match self.free.get_mut(words).and_then(Vec::pop) {
            Some(block) => block,
            None => unsafe { alloc::alloc(Layout::array::<u64>(words).unwrap()) as *mut u64 },
        }
    }

    /// Takes back a block that [`Self::alloc`] gave out for `words` words.
    #[inline(always)]
    pub(crate) fn free(&mut self, block: *mut u64, words: usize) {
        match self.free.get_mut(words) {
            Some(blocks) => blocks.push(block),
            None => unsafe {
                alloc::dealloc(block as *mut u8, Layout::array::<u64>(words).unwrap());
            },
        }
    }
}

impl Drop for BlockPool {
    fn drop(&mut self) {
        for (words, blocks) in self.free.iter().enumerate() {
            for block in blocks {
                unsafe {
                    alloc::dealloc(*block as *mut u8, Layout::array::<u64>(words).unwrap());
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct BoxedValue(pub *mut u64);

impl BoxedValue {
    pub fn alloc(layout: BoxedLayout, vm: &mut VM) -> Self {
        let arr_size = layout.underlying_array_size();
        let ptr = vm.blocks.alloc(arr_size);
        vm.allocation_instrumenter
            .alloc(AllocationType::Heap, arr_size);
        unsafe {
            *ptr = layout.0;
            *ptr.offset(1) = 1;
            *ptr.offset(2) = u64::MAX; // table_id sentinel: no table assigned
        }
        // println!("allocing {:?} of size {} ({:?})", ptr, arr_size, layout.data_type());
        Self(ptr)
    }

    fn rc(&self) -> *mut u64 {
        unsafe { self.0.offset(1) }
    }

    pub fn layout(&self) -> BoxedLayout {
        unsafe { *(self.0 as *mut BoxedLayout) }
    }

    pub fn table_id(&self) -> *mut u64 {
        unsafe { self.0.offset(2) }
    }

    pub fn data(&self) -> *mut u64 {
        unsafe { self.0.offset(3) }
    }

    pub fn as_ad_const<F>(&self) -> *mut ADConst<F> {
        self.data() as *mut ADConst<F>
    }

    pub fn as_ad_witness(&self) -> *mut ADWitness {
        self.data() as *mut ADWitness
    }

    pub fn as_mul_const<F>(&self) -> *mut ADMulConst<F> {
        self.data() as *mut ADMulConst<F>
    }

    pub fn as_ad_sum<F>(&self) -> *mut ADSum<F> {
        self.data() as *mut ADSum<F>
    }

    #[inline(always)]
    pub fn bump_da<F: mavros_artifacts::MavrosField>(&self, amount: F, vm: &mut VM) {
        match self.layout().data_type() {
            DataType::ADConst => unsafe {
                *vm.data.as_ad.out_da.slot::<F>() += amount * (*self.as_ad_const::<F>()).value
            },
            DataType::ADWitness => unsafe {
                *vm.data
                    .as_ad
                    .out_da
                    .at::<F>((*self.as_ad_witness()).index as usize) += amount
            },
            DataType::ADSum => unsafe {
                let ad_sum = self.as_ad_sum::<F>();
                (*ad_sum).da += amount;
            },
            DataType::ADMulConst => unsafe {
                let ad_mul_const = self.as_mul_const::<F>();
                (*ad_mul_const).da += amount;
            },
            DataType::PrimArray => {
                panic!("bump_da for PrimArray")
            }
            DataType::BoxedArray => {
                panic!("bump_da for BoxedArray")
            }
            DataType::RefCell => {
                panic!("bump_da for RefCell")
            }
        }
    }

    #[inline(always)]
    pub fn bump_db<F: mavros_artifacts::MavrosField>(&self, amount: F, vm: &mut VM) {
        match self.layout().data_type() {
            DataType::ADConst => unsafe {
                *vm.data.as_ad.out_db.slot::<F>() += amount * (*self.as_ad_const::<F>()).value
            },
            DataType::ADWitness => unsafe {
                *vm.data
                    .as_ad
                    .out_db
                    .at::<F>((*self.as_ad_witness()).index as usize) += amount
            },
            DataType::ADSum => unsafe {
                let ad_sum = self.as_ad_sum::<F>();
                (*ad_sum).db += amount;
            },
            DataType::ADMulConst => unsafe {
                let ad_mul_const = self.as_mul_const::<F>();
                (*ad_mul_const).db += amount;
            },
            DataType::PrimArray => {
                panic!("bump_db for PrimArray")
            }
            DataType::BoxedArray => {
                panic!("bump_da for BoxedArray")
            }
            DataType::RefCell => {
                panic!("bump_db for RefCell")
            }
        }
    }

    #[inline(always)]
    pub fn bump_dc<F: mavros_artifacts::MavrosField>(&self, amount: F, vm: &mut VM) {
        match self.layout().data_type() {
            DataType::ADConst => unsafe {
                *vm.data.as_ad.out_dc.slot::<F>() += amount * (*self.as_ad_const::<F>()).value
            },
            DataType::ADWitness => unsafe {
                *vm.data
                    .as_ad
                    .out_dc
                    .at::<F>((*self.as_ad_witness()).index as usize) += amount
            },
            DataType::ADSum => unsafe {
                let ad_sum = self.as_ad_sum::<F>();
                (*ad_sum).dc += amount;
            },
            DataType::ADMulConst => unsafe {
                let ad_mul_const = self.as_mul_const::<F>();
                (*ad_mul_const).dc += amount;
            },
            DataType::PrimArray => {
                panic!("bump_dc for PrimArray")
            }
            DataType::BoxedArray => {
                panic!("bump_dc for BoxedArray")
            }
            DataType::RefCell => {
                panic!("bump_dc for RefCell")
            }
        }
    }

    // fn size(&self) -> usize {
    //     unsafe { *self.meta() }.size()
    // }

    /// Number of elements in an array or slice. A zero stride is invalid bytecode.
    pub fn array_len(&self, stride: usize) -> usize {
        assert!(stride > 0, "array element stride must be nonzero");
        self.layout().array_size() / stride
    }

    pub fn array_idx(&self, idx: usize, stride: usize) -> *mut u64 {
        unsafe { self.data().offset(idx as isize * stride as isize) }
    }

    pub fn inc_rc(&self, by: u64) {
        let rc = self.rc();
        unsafe {
            *rc += by;
        }
    }

    fn free(&self, vm: &mut VM) {
        let arr_size = self.layout().underlying_array_size();
        // A freed value has no references, which lets a second release of it be caught.
        unsafe { *self.rc() = 0 };
        vm.blocks.free(self.0, arr_size);
        vm.allocation_instrumenter
            .free(AllocationType::Heap, arr_size);
    }

    // #[inline(always)]
    pub fn dec_rc(&self, vm: &mut VM) {
        // Fast path: a value still held elsewhere is just a decrement. This is
        // by far the most common case, and it must not allocate the worklist.
        let rc = self.rc();
        if unsafe { *rc } > 1 {
            unsafe {
                *rc -= 1;
            }
            return;
        }

        (vm.field_ops.free_last_ref)(*self, vm);
    }

    /// Frees a value whose reference count is 1, with everything only it holds. A dying AD node
    /// back-propagates its derivatives, which are elements of `F`, into its children first.
    pub(crate) fn free_last_ref<F: mavros_artifacts::MavrosField>(self, vm: &mut VM) {
        // The VM lends its worklist, so that a free does not allocate one.
        let mut queue = std::mem::take(&mut vm.free_worklist);
        queue.push(self);
        while let Some(item) = queue.pop() {
            let rc = item.rc();
            let rc_val = unsafe { *rc };
            if rc_val == 1 {
                let layout = item.layout();
                match layout.data_type() {
                    DataType::PrimArray => {
                        item.free(vm);
                    }
                    DataType::BoxedArray => {
                        for i in 0..layout.array_size() {
                            let elem = unsafe { *(item.array_idx(i, 1) as *mut BoxedValue) };
                            queue.push(elem);
                        }
                        item.free(vm);
                    }
                    DataType::RefCell => {
                        if layout.ref_cell_elem_is_refcounted() {
                            let elem = unsafe { *(item.data() as *mut BoxedValue) };
                            if !elem.0.is_null() {
                                queue.push(elem);
                            }
                        }
                        item.free(vm);
                    }
                    DataType::ADConst => {
                        item.free(vm);
                    }
                    DataType::ADWitness => {
                        item.free(vm);
                    }
                    DataType::ADSum => {
                        let ad_sum = unsafe { *item.as_ad_sum::<F>() };
                        ad_sum.a.bump_da(ad_sum.da, vm);
                        ad_sum.a.bump_db(ad_sum.db, vm);
                        ad_sum.a.bump_dc(ad_sum.dc, vm);
                        ad_sum.b.bump_da(ad_sum.da, vm);
                        ad_sum.b.bump_db(ad_sum.db, vm);
                        ad_sum.b.bump_dc(ad_sum.dc, vm);
                        queue.push(ad_sum.a);
                        queue.push(ad_sum.b);
                        item.free(vm);
                    }
                    DataType::ADMulConst => {
                        let ad_mul_const = unsafe { *item.as_mul_const::<F>() };
                        ad_mul_const
                            .value
                            .bump_da(ad_mul_const.da * ad_mul_const.coeff, vm);
                        ad_mul_const
                            .value
                            .bump_db(ad_mul_const.db * ad_mul_const.coeff, vm);
                        ad_mul_const
                            .value
                            .bump_dc(ad_mul_const.dc * ad_mul_const.coeff, vm);
                        queue.push(ad_mul_const.value);
                        item.free(vm);
                    }
                }
            } else {
                assert_ne!(rc_val, 0, "a freed value was released again");
                unsafe {
                    *rc -= 1;
                }
            }
        }
        vm.free_worklist = queue;
        // let rc = self.rc();
        // let rc_val = unsafe { *rc };
        // // println!("dec_array_rc from {} at {:?}", unsafe { *rc }, self.0);
        // if rc_val - 1 == 0 {
        //     // println!("Array @{:?} needs to be freed", self.0);
        //     let meta = unsafe { *self.meta() };
        //     if meta.ptr_elems() {
        //         // println!("Array has ptr elements, dropping");
        //         for i in 0..meta.size() {
        //             let elem = unsafe { *(self.idx(i, 1) as *mut BoxedValue) };
        //             elem.dec_rc(vm);
        //         }
        //     }
        //     unsafe {
        //         alloc::dealloc(
        //             self.0 as *mut u8,
        //             Layout::array::<u64>(meta.size() + 2).unwrap(),
        //         );
        //         vm.allocation_instrumenter
        //             .free(AllocationType::Heap, meta.size() + 2);
        //     }
        // } else {
        //     unsafe {
        //         *rc -= 1;
        //     }
        // }
    }

    pub fn copy_if_reused(&self, vm: &mut VM) -> Self {
        let rc = self.rc();
        let rc_val = unsafe { *rc };

        if rc_val == 1 {
            // println!("Array @{:?} is dying, move instead of copy", self.0);
            *self
        } else {
            // println!("Array @{:?} is not dying, copy", self.0);
            let layout = self.layout();
            let new_array = BoxedValue::alloc(layout, vm);

            unsafe {
                ptr::copy_nonoverlapping(self.data(), new_array.data(), layout.array_size());
                // Decrement RC of the old array since we've cloned it.
                *rc -= 1;
            }
            new_array
        }
    }

    pub fn alloc_grown_slice(
        &self,
        extra_space_needed: usize,
        is_push_front: usize,
        vm: &mut VM,
    ) -> Self {
        let layout = self.layout();
        let current_space = layout.array_size();
        let is_boxed = layout.data_type() == DataType::BoxedArray;

        let new_array = BoxedValue::alloc(
            BoxedLayout::array(current_space + extra_space_needed, is_boxed),
            vm,
        );
        let existing_data_offset = if is_push_front != 0 {
            extra_space_needed
        } else {
            0
        };
        unsafe {
            ptr::copy_nonoverlapping(
                self.data(),
                new_array.data().add(existing_data_offset),
                current_space,
            );
        }

        let rc = self.rc();
        if unsafe { *rc } == 1 {
            self.free(vm);
        } else {
            if is_boxed {
                for i in 0..current_space {
                    let elem = unsafe { *(self.array_idx(i, 1) as *mut BoxedValue) };
                    elem.inc_rc(1);
                }
            }
            unsafe {
                *rc -= 1;
            }
        }
        new_array
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_freed_block_is_handed_out_again_for_its_size() {
        let mut pool = BlockPool::new();
        let block = pool.alloc(8);
        pool.free(block, 8);

        let other_size = pool.alloc(9);
        assert_ne!(other_size, block);
        assert_eq!(pool.alloc(8), block);

        pool.free(other_size, 9);
        pool.free(block, 8);
    }

    #[test]
    fn a_block_past_the_pooled_sizes_is_not_kept() {
        let mut pool = BlockPool::new();
        let block = pool.alloc(BlockPool::SIZES);
        pool.free(block, BlockPool::SIZES);
        assert!(pool.free.iter().all(Vec::is_empty));
    }
}
