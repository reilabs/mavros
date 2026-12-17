// Each loop carries a value together with a cast of it that costs nothing: a widening, a change of
// sign, an array seen as a vector. Such a cast shares the frame slot of the value it reads, so the
// back edge has to read the cast before it writes the next value. Where the order of the loop's
// variables decides which is written first, both orders are present.
fn main(x: u8, y: u32, s: i32, xs: [u32; 3]) {
    let mut a = x;
    let mut b = y;
    for _ in 0..3 {
        let widened = a as u32;
        a = a + 1;
        b = widened;
    }
    assert(a == 8);
    assert(b == 7);

    let mut d = y;
    let mut c = x;
    for _ in 0..3 {
        let widened = c as u32;
        c = c + 1;
        d = widened;
    }
    assert(c == 8);
    assert(d == 7);

    let mut p = y;
    let mut q = s;
    for _ in 0..5 {
        let signed = p as i32;
        p = q as u32;
        q = signed;
    }
    assert(p == 12);
    assert(q == 100);

    let mut view: [u32] = [y, y, y].as_vector();
    let mut array = xs;
    for _ in 0..3 {
        view = array.as_vector();
        array = [array[1], array[2], array[0] + y];
    }
    assert(view == [3, 101, 102].as_vector());
    assert(array == [101, 102, 103]);

    let mut array = xs;
    let mut view: [u32] = [y, y, y].as_vector();
    for _ in 0..3 {
        view = array.as_vector();
        array = [array[2], array[0], array[1] + y];
    }
    assert(view == [102, 3, 101].as_vector());
    assert(array == [101, 102, 103]);
}
