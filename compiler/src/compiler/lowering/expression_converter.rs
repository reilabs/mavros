//! Converts monomorphized AST expressions to SSA instructions.

use fm::{FileId, FileManager};
use noirc_errors::Location as NoirLocation;
use noirc_frontend::{
    ast::BinaryOpKind,
    hir_def::expr::Constructor,
    monomorphization::ast::{
        Assign, Binary, Definition, Expression, For, FuncId as AstFuncId, GlobalId, Ident, If,
        Index, LValue, Let, Literal, LocalId, Match, MatchCase, Type as AstType, While,
    },
};
use num_bigint::BigInt;
use num_traits::ToPrimitive;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use mavros_artifacts::FieldConfig;
use mavros_int_semantics::{IntBits, IntOp, Outcome, eval};

use crate::{
    collections::{HashMap, HashSet},
    compiler::{
        diagnostic::Diagnostic,
        lowering::type_converter::TypeConverter,
        ssa::{
            BlockId, FunctionId, SourceLocation, ValueId,
            hlssa::{
                ArithGroup, BinaryArithOpKind, Blob, CastTarget, CmpKind, Constant, Endianness,
                Radix, SequenceTargetType, SliceOpDir, Type, TypeExpr,
                builder::{HLBlockEmitter, HLEmitter, HLFunctionBuilder},
            },
        },
    },
};

/// Loop context for break/continue support.
struct LoopContext {
    /// The shared advance block for `for`, or the header for `while`/`loop`.
    continue_target: BlockId,

    /// The block containing the exit of the current loop.
    exit_block: BlockId,
}

/// Converts expressions within a single function.
pub struct ExpressionConverter<'a> {
    /// Maps LocalId to ValueId for variable bindings.
    ///
    /// For mutable variables, this stores the pointer to the value. For immutable variables, this
    /// stores the value directly.
    bindings: HashMap<LocalId, ValueId>,

    /// Tracks which LocalIds are mutable (their binding is a pointer)
    mutable_locals: HashSet<LocalId>,

    /// The Noir type of every `let`-bound local, plus
    /// every match case argument, since nested patterns match on those.
    ///
    /// The map only has to be complete for match scrutinees. The elaborator wraps the scrutinee
    /// in a fresh `let` (`wrap_in_let`) and nested matches run on fresh case-argument locals, so
    /// every scrutinee `convert_match` sees was recorded here.
    local_types: HashMap<LocalId, AstType>,

    /// Maps AST FuncId to SSA FunctionId
    function_mapper: &'a HashMap<AstFuncId, FunctionId>,

    /// Set of AST function IDs that are natively unconstrained
    natively_unconstrained: &'a HashSet<AstFuncId>,

    /// Type converter
    type_converter: TypeConverter,

    /// Stack of enclosing loop contexts for break/continue
    loop_stack: Vec<LoopContext>,

    /// Whether the current function is unconstrained
    in_unconstrained: bool,

    /// Maps GlobalId to global slot index
    global_slots: &'a HashMap<GlobalId, usize>,

    /// Maps GlobalId to an interned constant ValueId when the global initializer lowered to a
    /// constant.
    global_constants: &'a HashMap<GlobalId, ValueId>,

    /// Current block being emitted into
    current_block: BlockId,

    /// File manager used to turn Noir byte spans into user-facing source locations.
    file_manager: Option<&'a FileManager>,

    /// Memoized user-facing source paths keyed by Noir file id.
    source_files: RefCell<HashMap<FileId, Arc<str>>>,

    /// Refusals recorded while lowering, shared by every converter of the program.
    diagnostics: &'a RefCell<Vec<Diagnostic>>,

    /// Source anchor inherited by locationless child expressions. This starts at the Noir-internal
    /// fallback, but normally gets replaced by the nearest enclosing expression's real source
    /// location while lowering.
    current_source_location: SourceLocation,
}

/// A match scrutinee, plus its `Field` tag when the scrutinee is an enum.
struct Scrutinee {
    value: ValueId,
    ty: AstType,
    tag: Option<ValueId>,
}

/// The parts of a function's `Function` type.
pub(super) struct FunctionSignature<'a> {
    pub params: &'a [AstType],
    pub ret: &'a AstType,
    /// `Unit` for a function or a closure without captures.
    pub env: &'a AstType,
}

impl<'a> ExpressionConverter<'a> {
    pub fn new_with_globals(
        function_mapper: &'a HashMap<AstFuncId, FunctionId>,
        natively_unconstrained: &'a HashSet<AstFuncId>,
        in_unconstrained: bool,
        global_slots: &'a HashMap<GlobalId, usize>,
        global_constants: &'a HashMap<GlobalId, ValueId>,
        entry_block: BlockId,
        file_manager: Option<&'a FileManager>,
        diagnostics: &'a RefCell<Vec<Diagnostic>>,
    ) -> Self {
        Self {
            bindings: HashMap::default(),
            mutable_locals: HashSet::default(),
            local_types: HashMap::default(),
            function_mapper,
            natively_unconstrained,
            type_converter: TypeConverter::new(),
            loop_stack: Vec::new(),
            in_unconstrained,
            global_slots,
            global_constants,
            current_block: entry_block,
            file_manager,
            source_files: RefCell::new(HashMap::default()),
            diagnostics,
            current_source_location: SourceLocation::synthetic("Noir internal"),
        }
    }

    /// Emit instructions into the current block and stamp the freshly emitted ones with `location`.
    ///
    /// `emit` runs against the current block's emitter and returns the instruction's result; every
    /// instruction it pushes that does not already carry a location is annotated with `location`.
    fn emit_located<R>(
        &mut self,
        b: &mut HLFunctionBuilder<'_>,
        location: Option<NoirLocation>,
        emit: impl FnOnce(&mut HLBlockEmitter<'_>) -> R,
    ) -> R {
        let source_location = self.resolve_location(location);
        self.emit_at_source_location(b, source_location, emit)
    }

    fn emit_at_source_location<R>(
        &mut self,
        b: &mut HLFunctionBuilder<'_>,
        source_location: SourceLocation,
        emit: impl FnOnce(&mut HLBlockEmitter<'_>) -> R,
    ) -> R {
        let mut e = b
            .block(self.current_block)
            .with_source_location(source_location);
        emit(&mut e)
    }

    /// The `Function` type of an ident that names a function.
    ///
    /// Noir types a function value as the constrained/unconstrained pair of its variants, while
    /// `convert_ident` emits one `FnPtr`.
    pub(super) fn function_signature(
        ident: &noirc_frontend::monomorphization::ast::Ident,
    ) -> FunctionSignature<'_> {
        let declared: &AstType = &ident.typ;
        let signature = match declared {
            AstType::Tuple(pair) => pair.first().unwrap_or(declared),
            other => other,
        };
        let AstType::Function(params, ret, env, _) = signature else {
            ice!(
                "the ident `{}` names a function but is typed {declared:?}",
                ident.name
            )
        };
        FunctionSignature { params, ret, env }
    }

    /// The SSA type of an ident that names a function.
    fn function_ident_type(&self, ident: &noirc_frontend::monomorphization::ast::Ident) -> Type {
        let ret = Self::function_signature(ident).ret;
        Type::function_returning(vec![self.type_converter.convert_type(ret)])
    }

    /// Note: for `Definition::Function` idents, the Noir type may be
    /// `Tuple([Function, Function])` (constrained + unconstrained pair), but `convert_ident`
    /// produces a single scalar `FnPtr` value, so the pair is unwrapped rather than converted.
    ///
    /// Also, if the tuple element is itself a tuple, using `return_type` can be faulty, because
    /// `return_type` recurses through tuple elements. That recursion can then read through the
    /// tuple wrapping the function pair.
    fn tuple_element_type(&self, expr: &Expression) -> Type {
        match expr {
            Expression::Ident(ident) if matches!(&ident.definition, Definition::Function(_)) => {
                self.function_ident_type(ident)
            }
            Expression::Tuple(elements) => Type::tuple_of(
                elements
                    .iter()
                    .map(|e| self.tuple_element_type(e))
                    .collect(),
            ),
            other => self
                .type_converter
                .convert_type(&Self::expression_type(other)),
        }
    }

    /// Turn an optional Noir location into a definite `SourceLocation`.
    fn resolve_location(&self, location: Option<NoirLocation>) -> SourceLocation {
        location
            .and_then(|location| self.source_location(location))
            .unwrap_or_else(|| self.current_source_location.clone())
    }

    /// The definite source location of `expr`, for callers that emit on the converter's behalf.
    pub(super) fn expression_source_location(&self, expr: &Expression) -> SourceLocation {
        self.resolve_location(Self::expression_location(expr))
    }

    fn source_location(&self, location: NoirLocation) -> Option<SourceLocation> {
        let file_manager = self.file_manager?;
        let source = file_manager.fetch_file(location.file)?;
        let file_map = file_manager.as_file_map();
        let file = self.source_file(location.file)?;

        Some(SourceLocation::from_file_offsets(
            file,
            file_map,
            location.file,
            source,
            location.span.start(),
            location.span.end(),
        ))
    }

    fn source_file(&self, file: FileId) -> Option<Arc<str>> {
        if let Some(source_file) = self.source_files.borrow().get(&file).cloned() {
            return Some(source_file);
        }

        let file_manager = self.file_manager?;
        let path = file_manager.path(file)?;
        let source_file: Arc<str> = Arc::from(path.to_string_lossy().as_ref());
        self.source_files
            .borrow_mut()
            .insert(file, source_file.clone());
        Some(source_file)
    }

    /// Record an unsupported source construct as a diagnostic.
    pub(super) fn reject_unsupported(&self, message: String, location: Option<NoirLocation>) {
        // Noir's wrappers for higher-order oracles carry dummy locations. File id zero is a
        // real stdlib file, so resolving one would blame unrelated source text.
        let source_location = if location == Some(NoirLocation::dummy()) {
            SourceLocation::synthetic("Noir generated")
        } else {
            self.resolve_location(location)
        };
        let source = location
            .filter(|location| *location != NoirLocation::dummy())
            .and_then(|location| self.file_manager?.fetch_file(location.file))
            .map(Arc::from);
        self.reject_at(message, source_location, source)
    }

    /// [`Self::reject_unsupported`] at a location already resolved, rendered against `source`
    /// where the caller has the file's text.
    fn reject_at(&self, message: String, location: SourceLocation, source: Option<Arc<str>>) {
        let mut diagnostic = Diagnostic::error(message, location);
        if let Some(source) = source {
            diagnostic = diagnostic.with_source(source);
        }
        let mut diagnostics = self.diagnostics.borrow_mut();
        if !diagnostics.contains(&diagnostic) {
            diagnostics.push(diagnostic);
        }
    }

    /// A value of `typ` standing in for a refused one.
    fn placeholder(
        &mut self,
        b: &mut HLFunctionBuilder<'_>,
        location: Option<NoirLocation>,
        typ: &Type,
    ) -> ValueId {
        if typ.is_function() {
            return b.emit_const(Constant::FnPtr(b.ssa.get_unique_entrypoint_id()));
        }
        self.emit_located(b, location, |e| e.default_value(typ))
    }

    pub(super) fn expression_location(expr: &Expression) -> Option<NoirLocation> {
        match expr {
            Expression::Ident(ident) => ident.location,
            Expression::Literal(lit) => Self::literal_location(lit),
            Expression::Block(exprs) => exprs.last().and_then(Self::expression_location),
            Expression::Unary(unary) => Some(unary.location),
            Expression::Binary(binary) => Some(binary.location),
            Expression::Index(index) => Some(index.location),
            Expression::Cast(cast) => Some(cast.location),
            Expression::For(for_expr) => Some(for_expr.start_range_location),
            Expression::Loop(body)
            | Expression::Semi(body)
            | Expression::Clone(body)
            | Expression::Drop(body) => Self::expression_location(body),
            Expression::While(while_expr) => Self::expression_location(&while_expr.condition),
            Expression::If(if_expr) => Self::expression_location(&if_expr.condition),
            Expression::Tuple(exprs) => exprs.first().and_then(Self::expression_location),
            Expression::ExtractTupleField(tuple_expr, _) => Self::expression_location(tuple_expr),
            Expression::Call(call) => Some(call.location),
            Expression::Let(let_expr) => Self::expression_location(&let_expr.expression),
            Expression::Constrain(_, location, _) => Some(*location),
            Expression::Assign(assign) => Self::lvalue_location(&assign.lvalue)
                .or_else(|| Self::expression_location(&assign.expression)),
            Expression::Match(m) => m
                .cases
                .first()
                .map(|case| &case.branch)
                .or_else(|| m.default_case.as_deref())
                .and_then(Self::expression_location),
            Expression::Break | Expression::Continue => None,
        }
    }

    fn literal_location(
        lit: &noirc_frontend::monomorphization::ast::Literal,
    ) -> Option<NoirLocation> {
        use noirc_frontend::monomorphization::ast::Literal;

        match lit {
            Literal::Integer(_, _, location) => Some(*location),
            Literal::Array(array_lit) | Literal::Vector(array_lit) => array_lit
                .contents
                .first()
                .and_then(Self::expression_location),
            Literal::Repeated { element, .. } => Self::expression_location(element),
            Literal::FmtStr(_, _, captures) => Self::expression_location(captures),
            Literal::Bool(_) | Literal::Unit | Literal::Str(_) => None,
        }
    }

    fn lvalue_location(lvalue: &LValue) -> Option<NoirLocation> {
        match lvalue {
            LValue::Ident(ident) => ident.location,
            LValue::Index { location, .. } => Some(*location),
            LValue::MemberAccess { object, .. }
            | LValue::Dereference {
                reference: object, ..
            }
            | LValue::Clone(object) => Self::lvalue_location(object),
        }
    }

    pub fn current_block(&self) -> BlockId {
        self.current_block
    }

    /// Bind an immutable local variable to a value
    pub fn bind_local(&mut self, local_id: LocalId, value: ValueId) {
        self.bindings.insert(local_id, value);
    }

    /// Bind a mutable local variable - allocates a pointer and stores the initial value
    pub fn bind_local_mut(
        &mut self,
        local_id: LocalId,
        value_id: ValueId,
        b: &mut HLFunctionBuilder<'_>,
        location: SourceLocation,
    ) {
        let mut e = b.block(self.current_block).with_source_location(location);
        let ptr = e.alloc(value_id);
        drop(e);
        self.bindings.insert(local_id, ptr);
        self.mutable_locals.insert(local_id);
    }

    /// Convert an expression to SSA instructions.
    pub fn convert_expression(
        &mut self,
        expr: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let source_location = self.resolve_location(Self::expression_location(expr));
        let previous_source_location =
            std::mem::replace(&mut self.current_source_location, source_location);
        let result = self.convert_expression_inner(expr, b);
        self.current_source_location = previous_source_location;
        result
    }

    /// Evaluate an expression where storage or an operand requires an SSA value.
    /// Unit literals, statements and effect-only builtins run for their side effects,
    /// then materialize an empty tuple here when they have no SSA result.
    pub(super) fn convert_value(
        &mut self,
        expr: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> ValueId {
        self.convert_expression(expr, b).unwrap_or_else(|| {
            assert!(
                matches!(Self::expression_type(expr), AstType::Unit),
                "non-unit expression did not produce an SSA value"
            );
            self.emit_located(b, Self::expression_location(expr), |e| {
                e.mk_tuple(vec![], vec![])
            })
        })
    }

    fn convert_expression_inner(
        &mut self,
        expr: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match expr {
            Expression::Ident(ident) => self.convert_ident(ident, b),
            Expression::Binary(binary) => self.convert_binary(binary, b),
            Expression::Let(let_expr) => self.convert_let(let_expr, b),
            Expression::Block(exprs) => self.convert_block(exprs, b),
            Expression::Constrain(constraint_expr, location, _msg) => {
                self.convert_constrain(constraint_expr, Some(*location), b)
            }
            Expression::Semi(inner) => {
                // Semi expressions evaluate the inner expression and discard the result
                self.convert_expression(inner, b);
                None
            }
            Expression::Literal(lit) => self.convert_literal(lit, b),
            Expression::Tuple(exprs) => self.convert_tuple(exprs, b),
            Expression::Call(call) => self.convert_call(call, b),
            Expression::Assign(assign) => self.convert_assign(assign, b),
            Expression::For(for_expr) => self.convert_for(for_expr, b),
            Expression::Index(index) => self.convert_index(index, b),
            Expression::ExtractTupleField(tuple_expr, idx) => {
                self.convert_extract_tuple_field(tuple_expr, *idx, b)
            }
            Expression::Cast(cast) => self.convert_cast(cast, b),
            Expression::If(if_expr) => self.convert_if(if_expr, b),
            Expression::Unary(unary) => self.convert_unary(unary, b),
            Expression::Clone(inner) => self.convert_expression(inner, b),
            Expression::Drop(_) => None,
            Expression::Break => {
                let ctx = self.loop_stack.last().expect("break outside of loop");
                let exit_block = ctx.exit_block;
                assert!(!b.block(self.current_block).is_terminated());
                b.block(self.current_block)
                    .terminate_jmp(exit_block, vec![]);
                // Create a dead block for any subsequent code
                let dead = b.add_block(|_| {});
                self.current_block = dead;
                None
            }
            Expression::Continue => {
                let ctx = self.loop_stack.last().expect("continue outside of loop");
                assert!(!b.block(self.current_block).is_terminated());
                b.block(self.current_block)
                    .terminate_jmp(ctx.continue_target, vec![]);
                // Create a dead block for any subsequent code
                let dead = b.add_block(|_| {});
                self.current_block = dead;
                None
            }
            Expression::While(w) => self.convert_while(w, b),
            Expression::Loop(body) => self.convert_loop(body, b),
            Expression::Match(m) => self.convert_match(m, b),
        }
    }

    /// The current value of a local. Mutable locals are bound to a pointer, so read through it.
    fn local_value(
        &mut self,
        local_id: LocalId,
        location: Option<NoirLocation>,
        b: &mut HLFunctionBuilder<'_>,
    ) -> ValueId {
        let value = *self
            .bindings
            .get(&local_id)
            .unwrap_or_else(|| ice!("Undefined local variable: {:?}", local_id));
        if self.mutable_locals.contains(&local_id) {
            self.emit_located(b, location, |e| e.load(value))
        } else {
            value
        }
    }

    fn convert_ident(&mut self, ident: &Ident, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        match &ident.definition {
            Definition::Local(local_id) => Some(self.local_value(*local_id, ident.location, b)),
            Definition::Function(func_id) => {
                let ssa_func_id = self
                    .function_mapper
                    .get(func_id)
                    .unwrap_or_else(|| ice!("Undefined function: {:?}", func_id));
                // Return a function pointer constant
                let value_id = b.emit_const(Constant::FnPtr(*ssa_func_id));
                Some(value_id)
            }
            Definition::Builtin(name) => {
                todo!("Builtin function not yet supported: {}", name)
            }
            Definition::LowLevel(name) => {
                todo!("LowLevel function not yet supported: {}", name)
            }
            // The frontend rejects oracle references from source. Keep this check for
            // hand-built monomorphic programs that bypass the frontend.
            Definition::Oracle { name, .. } => {
                self.reject_unsupported(
                    format!("oracle functions are not supported by Mavros: `{name}`"),
                    ident.location,
                );
                let typ = match ident.typ.as_ref() {
                    AstType::Tuple(pair) if matches!(pair.first(), Some(AstType::Function(..))) => {
                        self.type_converter.convert_type(&pair[0])
                    }
                    _ => self.type_converter.convert_type(&ident.typ),
                };
                Some(self.placeholder(b, ident.location, &typ))
            }
            Definition::Global(global_id) => {
                if let Some(value) = self.global_constants.get(global_id) {
                    return Some(*value);
                }
                let slot = *self
                    .global_slots
                    .get(global_id)
                    .unwrap_or_else(|| ice!("Undefined global: {:?}", global_id));
                let typ = self.type_converter.convert_type(&ident.typ);
                let value =
                    self.emit_located(b, ident.location, |e| e.read_global(slot as u64, typ));
                Some(value)
            }
        }
    }

    fn convert_binary(
        &mut self,
        binary: &Binary,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let lhs = self.convert_value(&binary.lhs, b);
        let rhs = self.convert_value(&binary.rhs, b);

        // This is where signedness enters the compiler, and after it there is no second source: the
        // HLSSA type carries no sign, so every downstream decision reads the opcode this line ends
        // up choosing. Get it wrong here and nothing below can notice.
        //
        // It comes from the **left operand**, never from `binary` itself: `return_type()` on a
        // `Binary` short-circuits to `Bool` for every comparator, which would silently erase the
        // operand sign for `Less`. Noir requires the two operands of a binary operator to have the
        // same type -- including a shift, whose amount takes the value's own type rather than a
        // fixed `u8` -- so the left one is authoritative and the right cannot disagree.
        let signed = operand_is_signed(&binary.lhs);

        let arith = |g| BinaryArithOpKind::checked_with_sign(g, signed);
        let result = self.emit_located(b, Some(binary.location), |e| match binary.operator {
            BinaryOpKind::Add => e.bin(arith(ArithGroup::Add), lhs, rhs),
            BinaryOpKind::Subtract => e.bin(arith(ArithGroup::Sub), lhs, rhs),
            BinaryOpKind::Multiply => e.bin(arith(ArithGroup::Mul), lhs, rhs),
            BinaryOpKind::Divide => e.bin(arith(ArithGroup::Div), lhs, rhs),
            BinaryOpKind::Equal => e.eq(lhs, rhs),
            BinaryOpKind::NotEqual => {
                let eq = e.eq(lhs, rhs);
                e.not(eq)
            }
            BinaryOpKind::Less => e.cmp(lhs, rhs, CmpKind::lt(signed)),
            BinaryOpKind::LessEqual => {
                let gt = e.cmp(rhs, lhs, CmpKind::lt(signed));
                e.not(gt)
            }
            BinaryOpKind::Greater => e.cmp(rhs, lhs, CmpKind::lt(signed)),
            BinaryOpKind::GreaterEqual => {
                let lt = e.cmp(lhs, rhs, CmpKind::lt(signed));
                e.not(lt)
            }
            BinaryOpKind::And => e.and(lhs, rhs),
            BinaryOpKind::Or => e.or(lhs, rhs),
            BinaryOpKind::Xor => e.xor(lhs, rhs),
            BinaryOpKind::Modulo => e.bin(arith(ArithGroup::Rem), lhs, rhs),
            BinaryOpKind::ShiftLeft => e.bin(arith(ArithGroup::Shl), lhs, rhs),
            BinaryOpKind::ShiftRight => e.bin(arith(ArithGroup::Shr), lhs, rhs),
        });

        Some(result)
    }

    fn convert_let(&mut self, let_expr: &Let, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        let value = self.convert_value(&let_expr.expression, b);

        if let_expr.mutable {
            // Use a single pointer for the whole value.
            // Nested field/index updates are handled by the descend-modify-ascend
            // pattern in convert_assign.
            let ptr = self.emit_located(b, Self::expression_location(&let_expr.expression), |e| {
                e.alloc(value)
            });
            self.bindings.insert(let_expr.id, ptr);
            self.mutable_locals.insert(let_expr.id);
        } else {
            // Immutable - store single materialized value
            self.bindings.insert(let_expr.id, value);
        }
        self.local_types
            .insert(let_expr.id, Self::expression_type(&let_expr.expression));
        None
    }

    fn convert_block(
        &mut self,
        exprs: &[Expression],
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let mut last_result = None;
        for expr in exprs {
            last_result = self.convert_expression(expr, b);
        }
        last_result
    }

    fn convert_assign(
        &mut self,
        assign: &Assign,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let new_value = self.convert_value(&assign.expression, b);
        self.write_lvalue(&assign.lvalue, new_value, b);
        None
    }

    /// Replace the whole destination without reading its old element. Partial updates such as
    /// `a[i].field = value` still use `with_lvalue_ref` to preserve the other fields.
    fn write_lvalue(&mut self, lvalue: &LValue, new_value: ValueId, b: &mut HLFunctionBuilder<'_>) {
        match lvalue {
            LValue::Clone(inner) => return self.write_lvalue(inner, new_value, b),
            LValue::Index {
                array,
                index,
                location,
                ..
            } => {
                let array_value = self.read_lvalue(array, b);
                let idx = self.convert_expression(index, b).unwrap();
                let updated = self.emit_located(b, Some(*location), |e| {
                    e.array_set(array_value, idx, new_value)
                });
                self.write_lvalue(array, updated, b);
                return;
            }
            _ => {}
        }
        self.with_lvalue_ref(
            lvalue,
            b,
            &|this: &mut Self, ptr, b: &mut HLFunctionBuilder<'_>| {
                this.emit_located(b, Self::lvalue_location(lvalue), |e| {
                    e.store(ptr, new_value)
                });
            },
        );
    }

    fn with_lvalue_ref(
        &mut self,
        lvalue: &LValue,
        b: &mut HLFunctionBuilder<'_>,
        f: &dyn Fn(&mut Self, ValueId, &mut HLFunctionBuilder<'_>),
    ) {
        if let Some(ptr) = self.try_lvalue_ref(lvalue, b) {
            f(self, ptr, b);
            return;
        }

        match lvalue {
            LValue::Ident(_) => ice!("Cannot assign to non-addressable lvalue: {:?}", lvalue),
            LValue::MemberAccess {
                object,
                field_index,
            } => {
                self.with_lvalue_ref(
                    object,
                    b,
                    &|this: &mut Self, tuple_ref, b: &mut HLFunctionBuilder<'_>| {
                        let field_ref = this.emit_located(b, Self::lvalue_location(object), |e| {
                            e.tuple_ref_proj(tuple_ref, *field_index)
                        });
                        f(this, field_ref, b);
                    },
                );
            }
            LValue::Index {
                array,
                index,
                element_type: _,
                location,
            } => {
                let array_value = self.read_lvalue(array, b);
                let idx = self.convert_expression(index, b).unwrap();
                let element =
                    self.emit_located(b, Some(*location), |e| e.array_get(array_value, idx));
                let element_ref = self.emit_located(b, Some(*location), |e| e.alloc(element));

                f(self, element_ref, b);

                let element = self.emit_located(b, Some(*location), |e| e.load(element_ref));
                let updated = self.emit_located(b, Some(*location), |e| {
                    e.array_set(array_value, idx, element)
                });
                self.write_lvalue(array, updated, b);
            }
            LValue::Dereference { .. } => ice_unreachable!("dereference lvalues have refs"),
            LValue::Clone(inner) => self.with_lvalue_ref(inner, b, f),
        }
    }

    fn read_lvalue(&mut self, lvalue: &LValue, b: &mut HLFunctionBuilder<'_>) -> ValueId {
        match lvalue {
            LValue::Ident(ident) => self.convert_ident(ident, b).unwrap(),
            LValue::Dereference { reference, .. } => {
                let ptr = self.read_lvalue(reference, b);
                self.emit_located(b, Self::lvalue_location(reference), |e| e.load(ptr))
            }
            LValue::MemberAccess {
                object,
                field_index,
            } => {
                let object_location = Self::lvalue_location(object);
                if let Some(tuple_ref) = self.try_lvalue_ref(object, b) {
                    let field_ref = self.emit_located(b, object_location, |e| {
                        e.tuple_ref_proj(tuple_ref, *field_index)
                    });
                    return self.emit_located(b, object_location, |e| e.load(field_ref));
                }

                let tuple = self.read_lvalue(object, b);
                self.emit_located(b, object_location, |e| e.tuple_proj(tuple, *field_index))
            }
            LValue::Index { array, index, .. } => {
                let array_value = self.read_lvalue(array, b);
                let idx = self.convert_expression(index, b).unwrap();
                self.emit_located(b, Self::expression_location(index), |e| {
                    e.array_get(array_value, idx)
                })
            }
            LValue::Clone(inner) => self.read_lvalue(inner, b),
        }
    }

    fn try_lvalue_ref(
        &mut self,
        lvalue: &LValue,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match lvalue {
            LValue::Ident(ident) => match &ident.definition {
                Definition::Local(local_id) if self.mutable_locals.contains(local_id) => {
                    Some(*self.bindings.get(local_id).unwrap())
                }
                _ => None,
            },
            LValue::Dereference { reference, .. } => Some(self.read_lvalue(reference, b)),
            LValue::MemberAccess {
                object,
                field_index,
            } => {
                let tuple_ref = self.try_lvalue_ref(object, b)?;
                Some(self.emit_located(b, Self::lvalue_location(object), |e| {
                    e.tuple_ref_proj(tuple_ref, *field_index)
                }))
            }
            LValue::Index { .. } => None,
            LValue::Clone(inner) => self.try_lvalue_ref(inner, b),
        }
    }

    fn convert_for(&mut self, for_expr: &For, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        // Evaluate start and end range once, before entering the loop.
        let start = self.convert_expression(&for_expr.start_range, b).unwrap();
        let end = self.convert_expression(&for_expr.end_range, b).unwrap();

        let index_type = self.type_converter.convert_type(&for_expr.index_type);
        let index_bit_size = index_type.get_bit_size(b.field());
        // HLSSA integer types carry only width; comparisons and arithmetic take their
        // signedness from the Noir index type.
        let index_signed = ast_type_is_signed(&for_expr.index_type);

        // A constant endpoint can use the simpler exclusive header only when end + 1
        // fits the index type. Delegate that check and addition to the integer model.
        let exclusive_end = if for_expr.inclusive {
            b.ssa().get_const(end).and_then(|constant| {
                let Constant::Int(end) = &*constant else {
                    return None;
                };
                let op = if index_signed {
                    IntOp::SAdd
                } else {
                    IntOp::UAdd
                };
                match eval(op, end, &IntBits::one(index_bit_size)) {
                    Outcome::Value(next) => Some(Constant::Int(next)),
                    Outcome::Rejected(_) => None,
                }
            })
        } else {
            None
        };
        let inclusive = for_expr.inclusive && exclusive_end.is_none();
        let end = exclusive_end.map(|end| b.emit_const(end)).unwrap_or(end);

        let loop_header = b.add_block(|_| {});
        let loop_body = b.add_block(|_| {});
        let loop_advance = b.add_block(|_| {});
        let exit_block = b.add_block(|_| {});
        let end_location = self.resolve_location(Some(for_expr.end_range_location));

        let loop_index = {
            let mut header = b
                .block(loop_header)
                .with_source_location(end_location.clone());
            let loop_index = header.add_parameter(index_type);
            assert!(!header.is_terminated());
            if inclusive {
                // Test index <= end without computing end + 1, which may overflow.
                let past_end = header.cmp(end, loop_index, CmpKind::lt(index_signed));
                header.terminate_jmp_if(past_end, exit_block, loop_body);
            } else {
                let cond = header.cmp(loop_index, end, CmpKind::lt(index_signed));
                header.terminate_jmp_if(cond, loop_body, exit_block);
            }
            loop_index
        };

        // Both continue and body fallthrough use this advance path. Inclusive loops
        // leave after processing the endpoint, before the shared increment can overflow.
        let increment_block = if inclusive {
            let increment_block = b.add_block(|_| {});
            let mut advance = b.block(loop_advance).with_source_location(end_location);
            let at_end = advance.cmp(loop_index, end, CmpKind::Eq);
            assert!(!advance.is_terminated());
            advance.terminate_jmp_if(at_end, exit_block, increment_block);
            increment_block
        } else {
            loop_advance
        };
        {
            let one = b.emit_const(index_step_one(index_bit_size));
            let location = self.resolve_location(Some(for_expr.start_range_location));
            let mut increment = b.block(increment_block).with_source_location(location);
            let next_index = increment.bin(
                BinaryArithOpKind::checked_with_sign(ArithGroup::Add, index_signed),
                loop_index,
                one,
            );
            assert!(!increment.is_terminated());
            increment.terminate_jmp(loop_header, vec![next_index]);
        }

        assert!(!b.block(self.current_block).is_terminated());
        b.block(self.current_block)
            .terminate_jmp(loop_header, vec![start]);

        self.current_block = loop_body;
        self.bindings.insert(for_expr.index_variable, loop_index);
        self.loop_stack.push(LoopContext {
            continue_target: loop_advance,
            exit_block,
        });
        self.convert_expression(&for_expr.block, b);
        self.loop_stack.pop();

        if !b.block(self.current_block).is_terminated() {
            b.block(self.current_block)
                .terminate_jmp(loop_advance, vec![]);
        }

        self.current_block = exit_block;
        None
    }

    fn convert_while(
        &mut self,
        while_expr: &While,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        // Create blocks: loop_header evaluates condition, loop_body runs body, exit_block continues
        let loop_header = b.add_block(|_| {});
        let loop_body = b.add_block(|_| {});
        let exit_block = b.add_block(|_| {});

        // Jump from current block to loop header
        assert!(!b.block(self.current_block).is_terminated());
        b.block(self.current_block)
            .terminate_jmp(loop_header, vec![]);

        // Evaluate the condition outside this loop's context: break/continue target the
        // enclosing loop. Evaluation can change current_block, so branch from its exit
        // rather than overwriting the header's terminator.
        self.current_block = loop_header;
        let cond = self.convert_expression(&while_expr.condition, b).unwrap();
        assert!(!b.block(self.current_block).is_terminated());
        b.block(self.current_block)
            .terminate_jmp_if(cond, loop_body, exit_block);

        // In loop body: push context, convert body, pop context, jump back to header
        self.current_block = loop_body;
        self.loop_stack.push(LoopContext {
            continue_target: loop_header,
            exit_block,
        });

        self.convert_expression(&while_expr.body, b);

        self.loop_stack.pop();

        // Jump back to header (if not already terminated by break/continue)
        if !b.block(self.current_block).is_terminated() {
            b.block(self.current_block)
                .terminate_jmp(loop_header, vec![]);
        }

        // Continue in exit block
        self.current_block = exit_block;

        // While loops don't produce a value
        None
    }

    fn convert_loop(
        &mut self,
        body: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        // loop { body } — only exits via break
        let loop_block = b.add_block(|_| {});
        let exit_block = b.add_block(|_| {});

        // Jump from current block to loop block
        assert!(!b.block(self.current_block).is_terminated());
        b.block(self.current_block)
            .terminate_jmp(loop_block, vec![]);

        // In loop block: push context, convert body, pop context, jump back
        self.current_block = loop_block;
        self.loop_stack.push(LoopContext {
            continue_target: loop_block,
            exit_block,
        });

        self.convert_expression(body, b);

        self.loop_stack.pop();

        // Jump back to loop block (if not already terminated by break/continue)
        if !b.block(self.current_block).is_terminated() {
            b.block(self.current_block)
                .terminate_jmp(loop_block, vec![]);
        }

        // Continue in exit block (only reachable via break)
        self.current_block = exit_block;

        // Loop doesn't produce a value
        None
    }

    /// Try to evaluate a boolean expression to a compile-time constant.
    /// Used to fold `if is_unconstrained()` / `if !is_unconstrained()`.
    fn try_eval_const_bool(&self, expr: &Expression) -> Option<bool> {
        match expr {
            Expression::Unary(unary)
                if matches!(unary.operator, noirc_frontend::ast::UnaryOp::Not) && !unary.skip =>
            {
                self.try_eval_const_bool(&unary.rhs).map(|b| !b)
            }
            Expression::Call(call) => {
                if let Expression::Ident(ident) = call.func.as_ref() {
                    if let Definition::Builtin(name) = &ident.definition {
                        if name == "is_unconstrained" {
                            return Some(self.in_unconstrained);
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn convert_if(&mut self, if_expr: &If, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        // Fold constant boolean conditions (e.g. if !is_unconstrained())
        // to avoid emitting dead branches that contain unsupported operations.
        if let Some(known) = self.try_eval_const_bool(&if_expr.condition) {
            if known {
                return self.convert_expression(&if_expr.consequence, b);
            } else if let Some(alt) = &if_expr.alternative {
                return self.convert_expression(alt, b);
            } else {
                return None;
            }
        }

        let condition = self.convert_expression(&if_expr.condition, b).unwrap();
        self.branch(
            condition,
            &if_expr.typ,
            |this, b| this.convert_expression(&if_expr.consequence, b),
            |this, b| {
                if_expr
                    .alternative
                    .as_ref()
                    .and_then(|alt| this.convert_expression(alt, b))
            },
            b,
        )
    }

    /// Lower a two-way conditional to `jmp_if` plus a merge block, returning the merged value.
    ///
    /// The current block is terminated with the `jmp_if`. Each closure then runs with
    /// `current_block` already set to its own fresh, unterminated block.
    ///
    /// `typ` decides the merge protocol. `Unit` means the merge block takes no parameter and the
    /// result is `None`. Any other type means the merge block takes one parameter of that type.
    fn branch(
        &mut self,
        condition: ValueId,
        typ: &AstType,
        then: impl FnOnce(&mut Self, &mut HLFunctionBuilder<'_>) -> Option<ValueId>,
        otherwise: impl FnOnce(&mut Self, &mut HLFunctionBuilder<'_>) -> Option<ValueId>,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let then_block = b.add_block(|_| {});
        let else_block = b.add_block(|_| {});
        let merge_block = b.add_block(|_| {});

        assert!(!b.block(self.current_block).is_terminated());
        b.block(self.current_block)
            .terminate_jmp_if(condition, then_block, else_block);

        let is_unit = matches!(typ, AstType::Unit);

        // Then branch
        self.current_block = then_block;
        let then_value = then(self, b);
        let then_exit = self.current_block;

        // Else branch
        self.current_block = else_block;
        let else_value = otherwise(self, b);
        let else_exit = self.current_block;

        assert!(!b.block(then_exit).is_terminated());
        assert!(!b.block(else_exit).is_terminated());
        if is_unit {
            b.block(then_exit).terminate_jmp(merge_block, vec![]);
            b.block(else_exit).terminate_jmp(merge_block, vec![]);
            self.current_block = merge_block;
            None
        } else {
            let result_type = self.type_converter.convert_type(typ);
            let merge_param = b.block(merge_block).add_parameter(result_type);
            b.block(then_exit)
                .terminate_jmp(merge_block, vec![then_value.unwrap()]);
            b.block(else_exit)
                .terminate_jmp(merge_block, vec![else_value.unwrap()]);
            self.current_block = merge_block;
            Some(merge_param)
        }
    }

    fn convert_match(&mut self, m: &Match, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        let (var, var_name) = &m.variable_to_match;
        let ty = self
            .local_types
            .get(var)
            .unwrap_or_else(|| ice!("no recorded type for match scrutinee `{var_name}` ({var:?})"))
            .clone();
        let value = self.local_value(*var, None, b);

        let tag = match m.cases.first().map(|first| &first.constructor) {
            Some(c) if is_enum_variant(c) => {
                let location = self.current_source_location.clone();
                Some(self.emit_at_source_location(b, location, |e| e.tuple_proj(value, 0)))
            }
            Some(
                Constructor::Variant(..)
                | Constructor::True
                | Constructor::False
                | Constructor::Int(_)
                | Constructor::Unit
                | Constructor::Tuple(_),
            )
            | None => None,
            Some(Constructor::Range(..)) => {
                ice!("range patterns are not produced by the current frontend")
            }
        };
        let scrutinee = Scrutinee { value, ty, tag };
        self.convert_cases(&scrutinee, &m.cases, m.default_case.as_deref(), &m.typ, b)
    }

    fn convert_cases(
        &mut self,
        s: &Scrutinee,
        cases: &[MatchCase],
        default: Option<&Expression>,
        typ: &AstType,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match cases {
            [] => {
                let default = default.expect("ICE: match with no cases and no default");
                self.convert_expression(default, b)
            }
            // With no default the last case is the only constructor left and can run untested.
            // That relies on the scrutinee having a finite constructor set. `Int` and `Range` do
            // not, and the elaborator always emits a default for them.
            [last]
                if default.is_none()
                    && !matches!(
                        last.constructor,
                        Constructor::Int(_) | Constructor::Range(..)
                    ) =>
            {
                let location = self.expression_source_location(&last.branch);
                self.convert_arm(s, last, location, b)
            }
            [case, rest @ ..] => {
                let location = self.expression_source_location(&case.branch);
                let (cond, arm_on_true) =
                    self.case_condition(s, &case.constructor, location.clone(), b);
                let arm = |this: &mut Self, b: &mut HLFunctionBuilder<'_>| {
                    this.convert_arm(s, case, location, b)
                };
                let others = |this: &mut Self, b: &mut HLFunctionBuilder<'_>| {
                    this.convert_cases(s, rest, default, typ, b)
                };
                if arm_on_true {
                    self.branch(cond, typ, arm, others, b)
                } else {
                    self.branch(cond, typ, others, arm, b)
                }
            }
        }
    }

    fn convert_arm(
        &mut self,
        s: &Scrutinee,
        case: &MatchCase,
        location: SourceLocation,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        self.bind_case_arguments(s, case, location, b);
        self.convert_expression(&case.branch, b)
    }

    /// The value to branch on for `constructor`, and whether the arm is the `then` side of that
    /// branch.
    fn case_condition(
        &mut self,
        s: &Scrutinee,
        constructor: &Constructor,
        location: SourceLocation,
        b: &mut HLFunctionBuilder<'_>,
    ) -> (ValueId, bool) {
        let value = s.value;
        match constructor {
            Constructor::Unit | Constructor::Tuple(_) => {
                ice!("{constructor:?} is a single-constructor pattern and is never tested")
            }
            Constructor::True => (value, true),
            Constructor::False => (value, false),
            Constructor::Int(int) => {
                let constant =
                    Self::integer_constant(int, &s.ty, b.field()).unwrap_or_else(|message| {
                        self.reject_at(message, location.clone(), None);
                        Self::zero_constant(&s.ty, b.field())
                    });
                let c = b.emit_const(constant);
                (
                    self.emit_at_source_location(b, location, |e| e.eq(value, c)),
                    true,
                )
            }
            // Only an enum scrutinee carries a tag; a struct pattern is single-constructor too.
            Constructor::Variant(_, idx) => {
                let tag = s.tag.unwrap_or_else(|| {
                    ice!("{constructor:?} is a single-constructor pattern and is never tested")
                });
                let c = b.emit_const(Constant::Field(b.field().constant(*idx as u128)));
                (
                    self.emit_at_source_location(b, location, |e| e.eq(tag, c)),
                    true,
                )
            }
            Constructor::Range(..) => {
                ice!("range patterns are not produced by the current frontend")
            }
        }
    }

    fn bind_case_arguments(
        &mut self,
        s: &Scrutinee,
        case: &MatchCase,
        location: SourceLocation,
        b: &mut HLFunctionBuilder<'_>,
    ) {
        if case.arguments.is_empty() {
            return;
        }

        let scrutinee = s.value;
        let AstType::Tuple(fields) = &s.ty else {
            ice!(
                "a case that binds arguments needs a tuple scrutinee, found {:?}",
                s.ty
            )
        };

        let (payload, payload_fields) = match &case.constructor {
            Constructor::Variant(_, idx) if is_enum_variant(&case.constructor) => {
                let AstType::Tuple(variant_fields) = &fields[idx + 1] else {
                    ice!(
                        "enum variant {idx} payload is not a tuple: {:?}",
                        fields[idx + 1]
                    )
                };
                let payload = self.emit_at_source_location(b, location.clone(), |e| {
                    e.tuple_proj(scrutinee, idx + 1)
                });
                (payload, variant_fields)
            }
            Constructor::Variant(..) | Constructor::Tuple(_) => (scrutinee, fields),
            other => ice!("match constructor {other:?} binds no arguments"),
        };

        assert_eq!(
            case.arguments.len(),
            payload_fields.len(),
            "ICE: match case {:?} binds {} arguments but the value has {} fields",
            case.constructor,
            case.arguments.len(),
            payload_fields.len()
        );
        for (i, ((local_id, _name), field_ty)) in
            case.arguments.iter().zip(payload_fields).enumerate()
        {
            let value =
                self.emit_at_source_location(b, location.clone(), |e| e.tuple_proj(payload, i));
            self.bind_local(*local_id, value);
            self.local_types.insert(*local_id, field_ty.clone());
        }
    }

    fn convert_unary(
        &mut self,
        unary: &noirc_frontend::monomorphization::ast::Unary,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        if unary.skip {
            if matches!(
                unary.operator,
                noirc_frontend::ast::UnaryOp::Reference { .. }
            ) {
                if let Some(ptr) = self.try_expression_ref(unary.rhs.as_ref(), b) {
                    return Some(ptr);
                }
            }
            return self.convert_expression(&unary.rhs, b);
        }
        match unary.operator {
            noirc_frontend::ast::UnaryOp::Reference { .. } => {
                if let Some(ptr) = self.try_expression_ref(unary.rhs.as_ref(), b) {
                    return Some(ptr);
                }

                // General case: evaluate the expression, alloc a fresh Ref, store into it.
                let value = self.convert_value(&unary.rhs, b);
                let ptr = self.emit_located(b, Some(unary.location), |e| e.alloc(value));
                Some(ptr)
            }
            noirc_frontend::ast::UnaryOp::Dereference { .. } => {
                let value = self.convert_expression(&unary.rhs, b).unwrap();
                let loaded = self.emit_located(b, Some(unary.location), |e| e.load(value));
                Some(loaded)
            }
            _ => {
                let value = self.convert_expression(&unary.rhs, b).unwrap();
                let zero_const = if matches!(unary.operator, noirc_frontend::ast::UnaryOp::Minus) {
                    use noirc_frontend::monomorphization::ast::Type as AstType;
                    Some(match Self::expression_type(&unary.rhs) {
                        // Zero is zero under either reading, and the negation that consumes it takes
                        // its sign from the negation's opcode.
                        AstType::Integer(_, bit_size) => Constant::int(bit_size as usize, 0),
                        _ => Constant::Field(b.field().constant(0u64)),
                    })
                } else {
                    None
                };
                let zero = zero_const.map(|zero_const| b.emit_const(zero_const));
                let result = self.emit_located(b, Some(unary.location), |e| match unary.operator {
                    noirc_frontend::ast::UnaryOp::Dereference { .. } => ice_unreachable!(),
                    noirc_frontend::ast::UnaryOp::Not => e.not(value),
                    noirc_frontend::ast::UnaryOp::Minus => {
                        // Negation is `0 - x`, and it takes its sign from `x` — the same source
                        // the zero constant above was already chosen from.
                        let kind = BinaryArithOpKind::checked_with_sign(
                            ArithGroup::Sub,
                            operand_is_signed(&unary.rhs),
                        );
                        e.bin(
                            kind,
                            zero.expect("minus should have a zero constant"),
                            value,
                        )
                    }
                    _ => ice_unreachable!(),
                });
                Some(result)
            }
        }
    }

    fn try_expression_ref(
        &mut self,
        expr: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match expr {
            Expression::Ident(ident) => match &ident.definition {
                Definition::Local(local_id) if self.mutable_locals.contains(local_id) => {
                    Some(*self.bindings.get(local_id).unwrap())
                }
                Definition::Local(local_id)
                    if Self::reference_pointee_type(&ident.typ).is_some() =>
                {
                    Some(*self.bindings.get(local_id).unwrap())
                }
                _ => None,
            },
            Expression::Unary(unary) => {
                if unary.skip {
                    self.try_expression_ref(unary.rhs.as_ref(), b)
                } else if matches!(
                    unary.operator,
                    noirc_frontend::ast::UnaryOp::Dereference { .. }
                ) {
                    Some(self.convert_expression(unary.rhs.as_ref(), b).unwrap())
                } else {
                    None
                }
            }
            Expression::ExtractTupleField(tuple_expr, idx) => {
                let tuple_ref = self.try_tuple_expression_ref(tuple_expr.as_ref(), b)?;
                Some(
                    self.emit_located(b, Self::expression_location(tuple_expr), |e| {
                        e.tuple_ref_proj(tuple_ref, *idx)
                    }),
                )
            }
            Expression::Clone(inner) => self.try_expression_ref(inner.as_ref(), b),
            _ => {
                if Self::reference_pointee_type(&Self::expression_type(expr)).is_some() {
                    self.convert_expression(expr, b)
                } else {
                    None
                }
            }
        }
    }

    fn try_tuple_expression_ref(
        &mut self,
        expr: &Expression,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match Self::expression_type(expr) {
            AstType::Reference(inner, _) if matches!(inner.as_ref(), AstType::Tuple(_)) => {
                self.convert_expression(expr, b)
            }
            AstType::Tuple(_) => self.try_expression_ref(expr, b),
            _ => None,
        }
    }

    fn reference_pointee_type(typ: &AstType) -> Option<AstType> {
        match typ {
            AstType::Reference(inner, _) => Some(inner.as_ref().clone()),
            _ => None,
        }
    }

    /// Recover aggregate types recursively: Noir's optional `return_type` can lose
    /// statement-shaped unit fields inside tuples, projections and format captures.
    fn expression_type(expr: &Expression) -> AstType {
        match expr {
            Expression::Clone(inner) => Self::expression_type(inner),
            Expression::Binary(binary) => {
                if binary.operator.is_comparator() {
                    AstType::Bool
                } else {
                    Self::expression_type(&binary.lhs)
                }
            }
            Expression::Block(exprs) => exprs
                .last()
                .map(Self::expression_type)
                .unwrap_or(AstType::Unit),
            Expression::Tuple(exprs) => {
                AstType::Tuple(exprs.iter().map(Self::expression_type).collect())
            }
            Expression::Literal(Literal::FmtStr(_, size, captures)) => {
                AstType::FmtString(*size as u32, Rc::new(Self::expression_type(captures)))
            }
            Expression::ExtractTupleField(tuple_expr, idx) => {
                match Self::expression_type(tuple_expr) {
                    AstType::Reference(inner, mutable) => match inner.as_ref() {
                        AstType::Tuple(fields) => {
                            AstType::Reference(Rc::new(fields[*idx].clone()), mutable)
                        }
                        other => ice!("Expected tuple reference, got {other:?}"),
                    },
                    AstType::Tuple(fields) => fields[*idx].clone(),
                    other => ice!("Expected tuple, got {other:?}"),
                }
            }
            Expression::Let(_)
            | Expression::Constrain(..)
            | Expression::Assign(_)
            | Expression::Semi(_)
            | Expression::Drop(_)
            | Expression::For(_)
            | Expression::Loop(_)
            | Expression::While(_)
            | Expression::Break
            | Expression::Continue => AstType::Unit,
            _ => expr
                .return_type()
                .expect("value expression must have a type")
                .into_owned(),
        }
    }

    fn convert_index(&mut self, index: &Index, b: &mut HLFunctionBuilder<'_>) -> Option<ValueId> {
        let idx = self.convert_expression(&index.index, b).unwrap();
        let mut collection = self.convert_expression(&index.collection, b).unwrap();
        // If the collection is a reference, load through it first
        if matches!(
            Self::expression_type(&index.collection),
            AstType::Reference(_, _)
        ) {
            collection = self.emit_located(b, Some(index.location), |e| e.load(collection));
        }
        let result = self.emit_located(b, Some(index.location), |e| e.array_get(collection, idx));
        Some(result)
    }

    fn convert_extract_tuple_field(
        &mut self,
        tuple_expr: &Expression,
        idx: usize,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let value = self.convert_expression(tuple_expr, b).unwrap();
        if matches!(
            Self::expression_type(tuple_expr),
            AstType::Reference(inner, _) if matches!(inner.as_ref(), AstType::Tuple(_))
        ) {
            return Some(
                self.emit_located(b, Self::expression_location(tuple_expr), |e| {
                    e.tuple_ref_proj(value, idx)
                }),
            );
        }
        let result = self.emit_located(b, Self::expression_location(tuple_expr), |e| {
            e.tuple_proj(value, idx)
        });
        Some(result)
    }

    fn convert_cast(
        &mut self,
        cast: &noirc_frontend::monomorphization::ast::Cast,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        use noirc_frontend::monomorphization::ast::Type as AstType;
        use noirc_frontend::shared::Signedness;

        let value = self.convert_expression(&cast.lhs, b).unwrap();

        // A Noir `Field` is as wide as the configured field's modulus.
        let field_bits = b.field().field_bit_size() as usize;

        let source_type = Self::expression_type(&cast.lhs);
        let (src_bits, src_signed) = match source_type {
            AstType::Field => (field_bits, false),
            AstType::Integer(signedness, bit_size) => {
                (bit_size as usize, signedness == Signedness::Signed)
            }
            AstType::Bool => (1, false),
            _ => (0, false),
        };

        let (target, target_bits) = match &cast.r#type {
            AstType::Field => (CastTarget::Field, field_bits),
            // A cast to an integer is a raw-bit conversion that truncates or zero-extends
            // identically under either reading.
            AstType::Integer(_, bit_size) => {
                let bits = *bit_size as usize;
                (CastTarget::Int(bits), bits)
            }
            AstType::Bool => (CastTarget::Int(1), 1),
            _ => ice!("Unsupported cast target type: {:?}", cast.r#type),
        };

        // A narrowing truncates on every source, so no bit window is put in front of it here: both
        // backends truncate a pure one, and `LowerWitnessNarrowingCast` windows a witnessed one.
        let result = self.emit_located(b, Some(cast.location), |e| {
            // Signed widening: sign-extend before casting. A cast into `Field` reads its source
            // unsigned, so only an integer target extends.
            let value = if src_signed
                && src_bits > 0
                && target_bits > src_bits
                && matches!(target, CastTarget::Int(_))
            {
                e.sext(value, src_bits, target_bits)
            } else {
                value
            };

            e.cast_to(target, value)
        });
        Some(result)
    }

    fn convert_constrain(
        &mut self,
        constraint_expr: &Expression,
        location: Option<NoirLocation>,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        let result = self.convert_expression(constraint_expr, b).unwrap();
        self.emit_located(b, location, |e| e.assert_bool(result));
        None
    }

    fn convert_literal(
        &mut self,
        lit: &noirc_frontend::monomorphization::ast::Literal,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        use noirc_frontend::monomorphization::ast::Literal;

        match lit {
            Literal::Bool(_) | Literal::Integer(_, _, _) => {
                let constant = self.scalar_literal_to_constant(lit, b.field()).unwrap();
                Some(b.emit_const(constant))
            }
            Literal::Unit => None,
            Literal::Array(array_lit) | Literal::Vector(array_lit) => {
                self.convert_array_literal(array_lit, b)
            }
            Literal::Repeated {
                element,
                length,
                is_vector,
                typ,
            } => {
                use noirc_frontend::monomorphization::ast::Type as AstType;
                let elem_ast_type = match typ {
                    AstType::Array(_, elem_type) => elem_type.as_ref(),
                    AstType::Vector(elem_type) => elem_type.as_ref(),
                    _ => ice!(
                        "Expected array/vector type for Repeated literal, got {:?}",
                        typ
                    ),
                };
                let element_val = self.convert_value(element, b);
                let len = *length as usize;
                let seq_type = if *is_vector {
                    SequenceTargetType::Slice
                } else {
                    SequenceTargetType::Array(len)
                };
                let elem_type = self.type_converter.convert_type(elem_ast_type);
                let result = self.emit_located(b, Self::expression_location(element), |e| {
                    e.mk_repeated(element_val, seq_type, len, elem_type)
                });
                Some(result)
            }
            Literal::Str(s) => {
                // str<N>: array of u8 (UTF-8 bytes)
                let elem_type = Type::int(8);
                let elems = s
                    .iter()
                    .map(|byte| Constant::int(8, *byte as u128))
                    .collect();
                let blob = b.emit_const(Constant::Blob(Blob::new(elem_type.clone(), elems)));
                let location = self.current_source_location.clone();
                let arr = self
                    .emit_at_source_location(b, location, |e| e.mk_seq_of_blob(elem_type, blob));
                Some(arr)
            }
            Literal::FmtStr(fragments, _count, captures) => {
                // fmtstr<N, T>: Tuple(Array(U(32), N), ...T_fields)
                use noirc_frontend::token::FmtStrFragment;

                // Build the codepoint array from fragments
                let mut codepoint_constants = Vec::new();
                for fragment in fragments {
                    let text = match fragment {
                        FmtStrFragment::String(s) => s.clone(),
                        FmtStrFragment::Interpolation(name, _) => format!("{{{name}}}"),
                    };
                    for c in text.chars() {
                        codepoint_constants.push(Constant::int(32, c as u128));
                    }
                }
                let cp_len = codepoint_constants.len();
                let blob = b.emit_const(Constant::Blob(Blob::new(
                    Type::int(32),
                    codepoint_constants,
                )));
                let cp_array = self.emit_located(b, Self::expression_location(captures), |e| {
                    e.mk_seq_of_blob(Type::int(32), blob)
                });

                // Convert captures (always a Tuple expression) and flatten
                let mut tuple_elems = vec![cp_array];
                let mut elem_types = vec![Type::int(32).array_of(cp_len)];
                if let Expression::Tuple(capture_exprs) = captures.as_ref() {
                    for expr in capture_exprs {
                        let val = self.convert_value(expr, b);
                        tuple_elems.push(val);
                        elem_types.push(
                            self.type_converter
                                .convert_type(&Self::expression_type(expr)),
                        );
                    }
                }

                let result = self.emit_located(b, Self::expression_location(captures), |e| {
                    e.mk_tuple(tuple_elems, elem_types)
                });
                Some(result)
            }
        }
    }

    fn convert_array_literal(
        &mut self,
        array_lit: &noirc_frontend::monomorphization::ast::ArrayLiteral,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        // Get the element type from the array/slice type
        let (arr_len, elem_ast_type) = match &array_lit.typ {
            noirc_frontend::monomorphization::ast::Type::Array(len, elem_type) => {
                (Some(*len), elem_type.as_ref())
            }
            noirc_frontend::monomorphization::ast::Type::Vector(elem_type) => {
                (None, elem_type.as_ref())
            }
            _ => ice!(
                "Expected array/slice type for array literal, got {:?}",
                array_lit.typ
            ),
        };

        let seq_type = match arr_len {
            Some(len) => SequenceTargetType::Array(len as usize),
            None => SequenceTargetType::Slice,
        };
        let elem_type = self.type_converter.convert_type(elem_ast_type);

        if let Some(elements) = self.const_scalar_array_elements(array_lit, &elem_type, b.field()) {
            debug_assert!(matches!(seq_type, SequenceTargetType::Array(_)));
            let blob = b.emit_const(Constant::Blob(Blob::new(elem_type.clone(), elements)));
            let result = self.emit_located(
                b,
                array_lit
                    .contents
                    .first()
                    .and_then(Self::expression_location),
                |e| e.mk_seq_of_blob(elem_type, blob),
            );
            return Some(result);
        }

        let elements: Vec<ValueId> = array_lit
            .contents
            .iter()
            .map(|e| self.convert_value(e, b))
            .collect();

        let result = self.emit_located(
            b,
            array_lit
                .contents
                .first()
                .and_then(Self::expression_location),
            |e| e.mk_seq(elements, seq_type, elem_type),
        );
        Some(result)
    }

    fn const_scalar_array_elements(
        &self,
        array_lit: &noirc_frontend::monomorphization::ast::ArrayLiteral,
        elem_type: &Type,
        field: FieldConfig,
    ) -> Option<Vec<Constant>> {
        if !Self::is_const_seq_scalar_type(elem_type) {
            return None;
        }
        if !matches!(
            &array_lit.typ,
            noirc_frontend::monomorphization::ast::Type::Array(_, _)
        ) {
            return None;
        }

        let mut constants = Vec::with_capacity(array_lit.contents.len());
        for expr in &array_lit.contents {
            let constant = self.scalar_expr_to_constant(expr, field)?;
            if !Self::constant_matches_type(&constant, elem_type) {
                return None;
            }
            constants.push(constant);
        }
        Some(constants)
    }

    fn scalar_expr_to_constant(&self, expr: &Expression, field: FieldConfig) -> Option<Constant> {
        match expr {
            Expression::Literal(lit) => self.scalar_literal_to_constant(lit, field),
            _ => None,
        }
    }

    /// The constant a scalar literal denotes, or [`None`] for a literal that is not a scalar. A
    /// literal that denotes no constant is refused at its own location.
    fn scalar_literal_to_constant(
        &self,
        lit: &noirc_frontend::monomorphization::ast::Literal,
        field: FieldConfig,
    ) -> Option<Constant> {
        use noirc_frontend::monomorphization::ast::Literal;

        match lit {
            Literal::Bool(bv) => {
                let value = if *bv { 1 } else { 0 };
                Some(Constant::int(1, value))
            }
            Literal::Integer(value, typ, location) => Some(
                Self::integer_constant(value, typ, field).unwrap_or_else(|message| {
                    self.reject_unsupported(message, Some(*location));
                    Self::zero_constant(typ, field)
                }),
            ),
            _ => None,
        }
    }

    /// The constant an integer literal of `typ` denotes, or why it denotes none.
    ///
    /// Only a `Field` literal crosses Noir's field boundary, and the frontend hands it over as the
    /// integer it was written as rather than reduced. A magnitude at or above the configured
    /// field's modulus is refused with a located diagnostic. An integer literal keeps its full
    /// magnitude even past the modulus.
    fn integer_constant(
        value: &noir_bigint::BigInt,
        typ: &AstType,
        field: FieldConfig,
    ) -> Result<Constant, String> {
        match typ {
            AstType::Field => {
                let invalid = || {
                    format!(
                        "the `Field` literal {value} does not fit the field: its magnitude is \
                         not below the {}-bit modulus",
                        field.field_bit_size()
                    )
                };

                // The configured field checks the magnitude against its modulus; Noir's build-time
                // field need not be the same field.
                let (sign, limbs) = value.to_u64_digits();
                let element = field.from_canonical_limbs(&limbs).ok_or_else(invalid)?;
                Ok(Constant::Field(if sign == noir_bigint::Sign::Minus {
                    -element
                } else {
                    element
                }))
            }
            AstType::Integer(_, bit_size) => {
                let bits = *bit_size as usize;
                // Bridge Noir's num-bigint 0.5 to the model's 0.4 without narrowing.
                let value = BigInt::from_signed_bytes_le(&value.to_signed_bytes_le());
                Ok(Constant::Int(IntBits::from_signed(bits, &value)))
            }
            AstType::Bool => Ok(Constant::int(
                1,
                value.to_u128().expect("boolean literal fits u128"),
            )),
            _ => ice!("integer constant with non-integer type {typ:?}"),
        }
    }

    /// The zero of `typ`, standing in for an integer constant that was refused.
    fn zero_constant(typ: &AstType, field: FieldConfig) -> Constant {
        Self::integer_constant(&noir_bigint::BigInt::from(0), typ, field)
            .unwrap_or_else(|message| ice!("zero is not a constant of {typ:?}: {message}"))
    }

    fn is_const_seq_scalar_type(typ: &Type) -> bool {
        matches!(typ.expr, TypeExpr::Field | TypeExpr::Int(_))
    }

    fn constant_matches_type(constant: &Constant, typ: &Type) -> bool {
        match (constant, &typ.expr) {
            (Constant::Field(_), TypeExpr::Field) => true,
            (Constant::Int(v), TypeExpr::Int(type_bits)) => v.bits() == *type_bits,
            _ => false,
        }
    }

    fn convert_tuple(
        &mut self,
        exprs: &[Expression],
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        if exprs.is_empty() {
            // Empty struct/tuple — still a value (e.g. A {})
            return Some(self.emit_at_source_location(
                b,
                self.current_source_location.clone(),
                |e| e.mk_tuple(vec![], vec![]),
            ));
        }

        // Convert each element to a single materialized value
        let values: Vec<ValueId> = exprs.iter().map(|e| self.convert_value(e, b)).collect();

        // Get types for each element
        let types: Vec<_> = exprs.iter().map(|e| self.tuple_element_type(e)).collect();

        // Always construct a materialized tuple
        let tuple = self.emit_located(b, exprs.first().and_then(Self::expression_location), |e| {
            e.mk_tuple(values, types)
        });
        Some(tuple)
    }

    // Ordinary calls always produce one value. Builtins and ignored print oracles
    // may only have effects, so the dispatcher keeps an optional result.
    fn convert_call(
        &mut self,
        call: &noirc_frontend::monomorphization::ast::Call,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        // Determine the function being called
        match call.func.as_ref() {
            Expression::Ident(ident) => {
                match &ident.definition {
                    Definition::Function(func_id) => {
                        Some(self.convert_static_call(func_id, call, b))
                    }
                    // Builtin/LowLevel calls handle their own argument conversion
                    // since some arguments (e.g. string messages) must be skipped
                    Definition::Builtin(name) => self.convert_builtin_call(name, call, b),
                    Definition::LowLevel(name) => self.convert_lowlevel_call(name, call, b),
                    Definition::Oracle { name, .. } if name == "print" => None,
                    // Defense in depth for hand-built programs; source calls are rejected
                    // by the frontend before reaching this lowering.
                    Definition::Oracle { name, .. } => {
                        self.reject_unsupported(
                            format!("oracle functions are not supported by Mavros: `{name}`"),
                            Some(call.location),
                        );
                        let typ = self.type_converter.convert_type(&call.return_type);
                        Some(self.placeholder(b, Some(call.location), &typ))
                    }
                    _ => todo!("Call to {:?} not yet supported", ident.definition),
                }
            }
            _ => {
                // Indirect call through a function pointer
                let args: Vec<ValueId> = call
                    .arguments
                    .iter()
                    .map(|arg| self.convert_value(arg, b))
                    .collect();

                let fn_ptr = self.convert_expression(&call.func, b).unwrap();
                let results =
                    self.emit_located(b, Some(call.location), |e| e.call_indirect(fn_ptr, args, 1));

                Some(results[0])
            }
        }
    }

    fn convert_static_call(
        &mut self,
        func_id: &AstFuncId,
        call: &noirc_frontend::monomorphization::ast::Call,
        b: &mut HLFunctionBuilder<'_>,
    ) -> ValueId {
        let args: Vec<ValueId> = call
            .arguments
            .iter()
            .map(|arg| self.convert_value(arg, b))
            .collect();

        let ssa_func_id = self
            .function_mapper
            .get(func_id)
            .unwrap_or_else(|| ice!("Undefined function: {:?}", func_id));

        // Constrained calling unconstrained: emit unconstrained call
        let is_unconstrained_call =
            !self.in_unconstrained && self.natively_unconstrained.contains(func_id);
        let ssa_func_id = *ssa_func_id;
        let results = self.emit_located(b, Some(call.location), |e| {
            if is_unconstrained_call {
                e.call_unconstrained(ssa_func_id, args, 1)
            } else {
                e.call(ssa_func_id, args, 1)
            }
        });

        results[0]
    }

    fn convert_builtin_call(
        &mut self,
        name: &str,
        call: &noirc_frontend::monomorphization::ast::Call,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match name {
            "assert_eq" => {
                let lhs = self.convert_value(&call.arguments[0], b);
                let rhs = self.convert_value(&call.arguments[1], b);
                self.emit_located(b, Some(call.location), |e| e.assert_eq(lhs, rhs));
                None
            }
            "static_assert" => {
                // static_assert(condition, message) - drop the string message
                let cond = self.convert_expression(&call.arguments[0], b).unwrap();
                self.emit_located(b, Some(call.location), |e| e.assert_bool(cond));
                None
            }
            "array_len" => {
                let arg_type = Self::expression_type(&call.arguments[0]);
                match &arg_type {
                    noirc_frontend::monomorphization::ast::Type::Array(len, _) => {
                        // Evaluate the argument for side effects (e.g., it may be a
                        // function call that emits constraints), then return the
                        // compile-time-known length.
                        self.convert_expression(&call.arguments[0], b);
                        let value = b.emit_const(Constant::int(32, *len as u128));
                        Some(value)
                    }
                    noirc_frontend::monomorphization::ast::Type::Vector(_) => {
                        let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                        let value =
                            self.emit_located(b, Some(call.location), |e| e.slice_len(slice));
                        Some(value)
                    }
                    _ => ice!("array_len called on non-array/slice type: {:?}", arg_type),
                }
            }
            "to_le_radix" => {
                // to_le_radix(value, radix) -> [u8; N]
                let input = self.convert_expression(&call.arguments[0], b).unwrap();
                let radix = self.convert_expression(&call.arguments[1], b).unwrap();
                let output_size = match call.return_type {
                    noirc_frontend::monomorphization::ast::Type::Array(len, _) => len as usize,
                    _ => ice!(
                        "to_le_radix must return an array, got {:?}",
                        call.return_type
                    ),
                };
                let result = self.emit_located(b, Some(call.location), |e| {
                    e.to_radix(input, Radix::Dyn(radix), Endianness::Little, output_size)
                });
                Some(result)
            }
            "to_be_radix" => {
                // to_be_radix(value, radix) -> [u8; N]
                let input = self.convert_expression(&call.arguments[0], b).unwrap();
                let radix = self.convert_expression(&call.arguments[1], b).unwrap();
                let output_size = match call.return_type {
                    noirc_frontend::monomorphization::ast::Type::Array(len, _) => len as usize,
                    _ => ice!(
                        "to_be_radix must return an array, got {:?}",
                        call.return_type
                    ),
                };
                let result = self.emit_located(b, Some(call.location), |e| {
                    e.to_radix(input, Radix::Dyn(radix), Endianness::Big, output_size)
                });
                Some(result)
            }
            "apply_range_constraint" => {
                let value = self.convert_expression(&call.arguments[0], b).unwrap();
                let bit_size = match &call.arguments[1] {
                    Expression::Literal(
                        noirc_frontend::monomorphization::ast::Literal::Integer(sf, _, _),
                    ) => sf.to_usize().expect("range constraint width fits usize"),
                    other => ice!(
                        "apply_range_constraint bit_size must be a constant, got {:?}",
                        other
                    ),
                };
                self.emit_located(b, Some(call.location), |e| e.rangecheck(value, bit_size));
                None
            }
            "field_less_than" => {
                let lhs = self.convert_expression(&call.arguments[0], b).unwrap();
                let rhs = self.convert_expression(&call.arguments[1], b).unwrap();
                let result = self.emit_located(b, Some(call.location), |e| e.ult(lhs, rhs));
                Some(result)
            }
            "is_unconstrained" => {
                let value = b
                    .ssa
                    .add_const(Constant::int(1, if self.in_unconstrained { 1 } else { 0 }));
                Some(value)
            }
            "black_box" => {
                // `black_box` is an identity with a best-effort optimization hint, which Mavros
                // currently ignores. Evaluate the argument exactly once, preserving its side
                // effects, and return its value. Statement-shaped arguments may produce None.
                // This does not promise an optimization barrier or depend on whether calls
                // are inlined or eliminated.
                self.convert_expression(&call.arguments[0], b)
            }
            "as_witness" => {
                // No-op hint, just evaluate the argument and discard
                self.convert_expression(&call.arguments[0], b);
                None
            }
            "assert_constant" => {
                // Statement-shaped unit expressions may have no SSA result. Their effects
                // still run; materialized empty tuples are trivially constant as well.
                if let Some(value) = self.convert_expression(&call.arguments[0], b) {
                    self.emit_located(b, Some(call.location), |e| e.assert_constant(value));
                }
                None
            }
            "str_as_bytes" => {
                let string_type = Self::expression_type(&call.arguments[0]);
                let input_type = self.type_converter.convert_type(&string_type);
                let output_type = self.type_converter.convert_type(&call.return_type);
                assert_eq!(
                    input_type, output_type,
                    "str_as_bytes input and output representations must match"
                );

                // str<N> and [u8; N] have the same SSA representation.
                self.convert_expression(&call.arguments[0], b)
            }
            "array_as_str_unchecked" => {
                let array_type = Self::expression_type(&call.arguments[0]);
                let input_type = self.type_converter.convert_type(&array_type);
                let output_type = self.type_converter.convert_type(&call.return_type);
                assert_eq!(
                    input_type, output_type,
                    "array_as_str_unchecked input and output representations must match"
                );

                // [u8; N] and str<N> have the same SSA representation. As specified by
                // the builtin, this conversion deliberately performs no UTF-8 validation.
                self.convert_expression(&call.arguments[0], b)
            }
            "to_le_bits" => {
                let input = self.convert_expression(&call.arguments[0], b).unwrap();
                let output_size = match call.return_type {
                    noirc_frontend::monomorphization::ast::Type::Array(len, _) => len as usize,
                    _ => ice!(
                        "to_le_bits must return an array, got {:?}",
                        call.return_type
                    ),
                };
                let result = self.emit_located(b, Some(call.location), |e| {
                    e.to_bits(input, Endianness::Little, output_size)
                });
                Some(result)
            }
            "to_be_bits" => {
                let input = self.convert_expression(&call.arguments[0], b).unwrap();
                let output_size = match call.return_type {
                    noirc_frontend::monomorphization::ast::Type::Array(len, _) => len as usize,
                    _ => ice!(
                        "to_be_bits must return an array, got {:?}",
                        call.return_type
                    ),
                };
                let result = self.emit_located(b, Some(call.location), |e| {
                    e.to_bits(input, Endianness::Big, output_size)
                });
                Some(result)
            }
            "as_vector" => {
                let array = self.convert_expression(&call.arguments[0], b).unwrap();
                let result = self.emit_located(b, Some(call.location), |e| {
                    e.cast_to(CastTarget::ArrayToSlice, array)
                });
                Some(result)
            }
            "vector_push_back" => {
                let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                let elem = self.convert_value(&call.arguments[1], b);
                Some(self.emit_located(b, Some(call.location), |e| {
                    e.slice_push(slice, vec![elem], SliceOpDir::Back)
                }))
            }
            "vector_push_front" => {
                let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                let elem = self.convert_value(&call.arguments[1], b);
                Some(self.emit_located(b, Some(call.location), |e| {
                    e.slice_push(slice, vec![elem], SliceOpDir::Front)
                }))
            }
            "vector_pop_back" | "vector_pop_front" => {
                let front = name == "vector_pop_front";
                let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                let tuple_ty = self.type_converter.convert_type(&call.return_type);
                let TypeExpr::Tuple(parts) = &tuple_ty.expr else {
                    ice!("vector pop builtin must return a tuple, got {tuple_ty}")
                };
                let parts = parts.clone();
                Some(self.emit_located(b, Some(call.location), |e| {
                    if front {
                        let (shrunk, elem) = e.slice_pop(slice, SliceOpDir::Front);
                        e.mk_tuple(vec![elem, shrunk], parts)
                    } else {
                        let (shrunk, elem) = e.slice_pop(slice, SliceOpDir::Back);
                        e.mk_tuple(vec![shrunk, elem], parts)
                    }
                }))
            }
            "vector_insert" => {
                let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                let index = self.convert_expression(&call.arguments[1], b).unwrap();
                let elem = self.convert_value(&call.arguments[2], b);
                Some(self.emit_located(b, Some(call.location), |e| {
                    e.slice_insert(slice, index, elem)
                }))
            }
            "vector_remove" => {
                let slice = self.convert_expression(&call.arguments[0], b).unwrap();
                let index = self.convert_expression(&call.arguments[1], b).unwrap();
                let tuple_ty = self.type_converter.convert_type(&call.return_type);
                let TypeExpr::Tuple(parts) = &tuple_ty.expr else {
                    ice!("vector remove builtin must return a tuple, got {tuple_ty}")
                };
                let parts = parts.clone();
                Some(self.emit_located(b, Some(call.location), |e| {
                    let (shrunk, elem) = e.slice_remove(slice, index);
                    e.mk_tuple(vec![shrunk, elem], parts)
                }))
            }
            _ => todo!("Builtin function '{}' not yet supported", name),
        }
    }

    fn convert_lowlevel_call(
        &mut self,
        name: &str,
        call: &noirc_frontend::monomorphization::ast::Call,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        // Handle mavros intrinsics directly
        if let Some(result) = self.try_convert_mavros_intrinsic(name, call, b) {
            return Some(result);
        }

        todo!("LowLevel function '{}' not yet supported", name)
    }

    /// Handle mavros-specific foreign functions directly in SSA, without
    /// requiring a Noir replacement crate.
    fn try_convert_mavros_intrinsic(
        &mut self,
        name: &str,
        call: &noirc_frontend::monomorphization::ast::Call,
        b: &mut HLFunctionBuilder<'_>,
    ) -> Option<ValueId> {
        match name {
            "unsafe_cast" => {
                use noirc_frontend::monomorphization::ast::Type as AstType;

                // The caller bounds the value (`unsafe_cast`'s contract), so no bit window. Only
                // the standard library calls it, and only at a scalar.
                let target = match &call.return_type {
                    AstType::Field => CastTarget::Field,
                    AstType::Bool => CastTarget::IntUnchecked(1),
                    AstType::Integer(_, bit_size) => CastTarget::IntUnchecked(*bit_size as usize),
                    other => ice!("unsafe_cast to a non-scalar {other:?}"),
                };

                let value = self.convert_expression(&call.arguments[0], b).unwrap();
                let result =
                    self.emit_located(b, Some(call.location), |e| e.cast_to(target, value));
                Some(result)
            }
            "spread_inner" => {
                let bits = Self::extract_const_u32(&call.arguments[1]);
                // `N` is how many bits of the `u32` are read.
                if !(1..=32).contains(&bits) {
                    self.reject_unsupported(
                        format!("`spread::<{bits}>` must read 1..=32 bits of its `u32`"),
                        Some(call.location),
                    );
                    let typ = self.type_converter.convert_type(&call.return_type);
                    return Some(self.placeholder(b, Some(call.location), &typ));
                }
                let value = self.convert_expression(&call.arguments[0], b).unwrap();
                let result =
                    self.emit_located(b, Some(call.location), |e| e.spread(value, bits as usize));
                Some(result)
            }
            "unspread_inner" => {
                let bits = Self::extract_const_u32(&call.arguments[1]);
                // `N` is the width of each half, so twice it is read of the `u64`.
                if !(1..=32).contains(&bits) {
                    self.reject_unsupported(
                        format!(
                            "`unspread::<{bits}>` must take halves of 1..=32 bits of its `u64`"
                        ),
                        Some(call.location),
                    );
                    let typ = self.type_converter.convert_type(&call.return_type);
                    return Some(self.placeholder(b, Some(call.location), &typ));
                }
                let value = self.convert_expression(&call.arguments[0], b).unwrap();
                let result = self.emit_located(b, Some(call.location), |e| {
                    let (odd, even) = e.unspread(value, 2 * bits as usize);
                    e.mk_tuple(vec![odd, even], vec![Type::int(32), Type::int(32)])
                });
                Some(result)
            }
            "unsafe_add" | "unsafe_sub" | "unsafe_mul" => {
                if !matches!(call.return_type, AstType::Integer(..)) {
                    self.reject_unsupported(
                        format!("`{name}` takes an integer type, not `{}`", call.return_type),
                        Some(call.location),
                    );
                    let typ = self.type_converter.convert_type(&call.return_type);
                    return Some(self.placeholder(b, Some(call.location), &typ));
                }
                let op = match (name, ast_type_is_signed(&call.return_type)) {
                    ("unsafe_add", false) => BinaryArithOpKind::UAddUnchecked,
                    ("unsafe_add", true) => BinaryArithOpKind::SAddUnchecked,
                    ("unsafe_sub", false) => BinaryArithOpKind::USubUnchecked,
                    ("unsafe_sub", true) => BinaryArithOpKind::SSubUnchecked,
                    (_, false) => BinaryArithOpKind::UMulUnchecked,
                    (_, true) => BinaryArithOpKind::SMulUnchecked,
                };
                let lhs = self.convert_value(&call.arguments[0], b);
                let rhs = self.convert_value(&call.arguments[1], b);
                let result = self.emit_located(b, Some(call.location), |e| e.bin(op, lhs, rhs));
                Some(result)
            }
            _ => None,
        }
    }

    /// Extract a compile-time constant u32 from a monomorphized expression.
    fn extract_const_u32(expr: &Expression) -> u32 {
        match expr {
            Expression::Literal(noirc_frontend::monomorphization::ast::Literal::Integer(
                signed_field,
                _typ,
                _location,
            )) => signed_field
                .to_u32()
                .expect("builtin integer argument fits u32"),
            _ => ice!("Expected a constant integer argument, got {:?}", expr),
        }
    }
}

/// The constant `1` a `for` loop steps by, at the index's width.
fn index_step_one(bit_size: usize) -> Constant {
    Constant::int(bit_size, 1)
}

/// Whether a Noir expression's value is read as two's complement.
/// Recover the type recursively: Noir's `return_type()` can lose a scalar's type
/// when it is projected from a tuple containing a statement-shaped unit field.
fn operand_is_signed(e: &Expression) -> bool {
    ast_type_is_signed(&ExpressionConverter::expression_type(e))
}

/// Whether a Noir type is a signed integer.
///
/// The frontend is the only place that can answer this: it is the last point at which a
/// `Signedness` exists, and everything downstream reads the sign off the operation instead.
fn ast_type_is_signed(t: &noirc_frontend::monomorphization::ast::Type) -> bool {
    use noirc_frontend::monomorphization::ast::Type as AstType;
    use noirc_frontend::shared::Signedness;

    matches!(t, AstType::Integer(Signedness::Signed, _))
}

/// Whether a match constructor is an enum variant, whose value is `(tag: Field, payload0, ...)`.
///
/// Noir's `Constructor::Variant` is used for both enum patterns and struct patterns. A struct is
/// treated as an enum with exactly one variant, so a struct pattern arrives as
/// `Variant(struct_type, 0)`. The lowered values look different though. An enum lowers to a tuple
/// whose first field is a `Field` tag and whose remaining fields are one payload tuple per
/// variant. A struct lowers to a plain tuple of its fields with no tag in front.
fn is_enum_variant(c: &Constructor) -> bool {
    matches!(c, Constructor::Variant(..)) && c.is_enum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::analysis::value_range_analysis::field_modulus;

    fn bn254_literal(value: noir_bigint::BigInt) -> Result<Constant, String> {
        ExpressionConverter::integer_constant(&value, &AstType::Field, FieldConfig::bn254())
    }

    /// A `Field` literal is refused at the modulus rather than reduced or panicked on: the
    /// frontend hands it over unreduced, and the configured field requires a canonical magnitude.
    #[test]
    fn a_field_literal_at_or_above_the_modulus_is_refused_with_a_message() {
        let modulus = noir_bigint::BigInt::from_signed_bytes_le(
            &field_modulus(FieldConfig::bn254()).to_signed_bytes_le(),
        );

        assert!(
            bn254_literal(&modulus - 1).is_ok(),
            "the top element is a field element"
        );
        assert!(
            bn254_literal(-(&modulus - 1u8)).is_ok(),
            "its negation is one too"
        );
        for value in [
            modulus.clone(),
            &modulus + 1,
            -modulus.clone(),
            noir_bigint::BigInt::from(1u8) << 254u32,
            noir_bigint::BigInt::from(1u8) << 300u32,
        ] {
            let message = bn254_literal(value.clone()).expect_err("at or above the modulus");
            assert!(
                message.contains("does not fit the field"),
                "{value}: {message}"
            );
        }
    }

    #[test]
    fn field_literals_preserve_magnitude_and_sign() {
        let field = FieldConfig::bn254();
        let modulus =
            noir_bigint::BigInt::from_signed_bytes_le(&field_modulus(field).to_signed_bytes_le());
        for (value, expected) in [
            (noir_bigint::BigInt::from(0), field.zero()),
            (noir_bigint::BigInt::from(42), field.constant(42u64)),
            (noir_bigint::BigInt::from(-42), -field.constant(42u64)),
            (&modulus - 1u8, -field.one()),
            (-(&modulus - 1u8), field.one()),
            (
                (noir_bigint::BigInt::from(1u8) << 200u32) + 7u8,
                field.two_pow(200) + field.constant(7u64),
            ),
        ] {
            assert_eq!(bn254_literal(value).unwrap(), Constant::Field(expected));
        }
    }

    /// An integer literal is not bounded by the modulus: a `u512` holds its full magnitude.
    #[test]
    fn an_integer_literal_keeps_its_magnitude_past_the_modulus() {
        use noirc_frontend::shared::Signedness;

        let value = noir_bigint::BigInt::from(1u8) << 300u32;
        let constant = ExpressionConverter::integer_constant(
            &value,
            &AstType::Integer(Signedness::Unsigned, 512),
            FieldConfig::bn254(),
        )
        .expect("an integer literal is not a field element");
        let Constant::Int(bits) = constant else {
            panic!("an integer literal is an integer constant, not {constant:?}");
        };
        assert_eq!(bits.bits(), 512);
        assert_eq!(bits.to_signed(), BigInt::from(1u8) << 300u32);
    }
}
