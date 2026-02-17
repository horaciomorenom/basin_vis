import numpy as np

# --- Plotting Surface Parser ---

class ExprNode:
    """Base class for expression tree nodes."""
    pass

class NumberNode(ExprNode):
    def __init__(self, value):
        self.value = value
    def __repr__(self):
        return f"{self.value}"

class VariableNode(ExprNode):
    def __init__(self, name):
        self.name = name
    def __repr__(self):
        return self.name

class BinaryOpNode(ExprNode):
    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right
    def __repr__(self):
        return f"({self.left} {self.op} {self.right})"

class UnaryNegNode(ExprNode):
    def __init__(self, operand):
        self.operand = operand
    def __repr__(self):
        return f"(-{self.operand})"

def tokenize(expr_str):
    """Tokenize an algebraic expression into (type, value) tuples."""
    tokens = []
    i = 0
    while i < len(expr_str):
        c = expr_str[i]
        if c.isspace():
            i += 1
        elif c in '+-*/^()':
            tokens.append(('OP', c))
            i += 1
        elif c.isdigit() or c == '.':
            j = i
            has_dot = (c == '.')
            while j + 1 < len(expr_str) and (expr_str[j+1].isdigit() or (expr_str[j+1] == '.' and not has_dot)):
                j += 1
                if expr_str[j] == '.':
                    has_dot = True
            tokens.append(('NUM', float(expr_str[i:j+1])))
            i = j + 1
        elif c.isalpha():
            j = i
            while j + 1 < len(expr_str) and expr_str[j+1].isalpha():
                j += 1
            tokens.append(('VAR', expr_str[i:j+1]))
            i = j + 1
        else:
            raise ValueError(f"Unexpected character '{c}' in expression")
    return tokens

class ExprParser:
    """Recursive descent parser for algebraic expressions.

    Grammar (precedence low -> high):
        expr  -> term (('+' | '-') term)*
        term  -> power (('*' | '/') power)*
        power -> unary ('^' power)?          [right-associative]
        unary -> '-' unary | atom
        atom  -> NUMBER | VARIABLE | '(' expr ')'
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        result = self.parse_expr()
        if self.pos < len(self.tokens):
            raise ValueError(f"Unexpected token after expression: {self.tokens[self.pos]}")
        return result

    def parse_expr(self):
        left = self.parse_term()
        while self.peek() and self.peek()[0] == 'OP' and self.peek()[1] in '+-':
            op = self.consume()[1]
            right = self.parse_term()
            left = BinaryOpNode(op, left, right)
        return left

    def parse_term(self):
        left = self.parse_power()
        while self.peek() and self.peek()[0] == 'OP' and self.peek()[1] in '*/':
            op = self.consume()[1]
            right = self.parse_power()
            left = BinaryOpNode(op, left, right)
        return left

    def parse_power(self):
        base = self.parse_unary()
        if self.peek() and self.peek()[0] == 'OP' and self.peek()[1] == '^':
            self.consume()
            exp = self.parse_power()
            base = BinaryOpNode('^', base, exp)
        return base

    def parse_unary(self):
        if self.peek() and self.peek()[0] == 'OP' and self.peek()[1] == '-':
            self.consume()
            operand = self.parse_unary()
            return UnaryNegNode(operand)
        return self.parse_atom()

    def parse_atom(self):
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok[0] == 'NUM':
            self.consume()
            return NumberNode(tok[1])
        elif tok[0] == 'VAR':
            self.consume()
            return VariableNode(tok[1])
        elif tok[0] == 'OP' and tok[1] == '(':
            self.consume()
            expr = self.parse_expr()
            nxt = self.peek()
            if not nxt or nxt != ('OP', ')'):
                raise ValueError("Missing closing parenthesis")
            self.consume()
            return expr
        else:
            raise ValueError(f"Unexpected token: {tok}")

def evaluate(node, variables):
    """Evaluate an expression tree. variables maps names to numpy arrays."""
    if isinstance(node, NumberNode):
        return node.value
    elif isinstance(node, VariableNode):
        if node.name not in variables:
            raise ValueError(f"Unknown variable '{node.name}' in surface expression")
        return variables[node.name]
    elif isinstance(node, UnaryNegNode):
        return -evaluate(node.operand, variables)
    elif isinstance(node, BinaryOpNode):
        left = evaluate(node.left, variables)
        right = evaluate(node.right, variables)
        if node.op == '+': return left + right
        elif node.op == '-': return left - right
        elif node.op == '*': return left * right
        elif node.op == '/': return left / right
        elif node.op == '^': return left ** right
    raise ValueError(f"Unknown node type: {type(node)}")

def parse_surface(surface_str):
    """Parse a surface string like 'y=-x' into components.

    Returns:
        dependent_var: The left-side variable ('x', 'y', or 'z')
        expr_tree: Parsed expression tree for the right side
        h_axis: Horizontal grid axis label (first free variable)
        v_axis: Vertical grid axis label (second free variable)
    """
    parts = surface_str.split('=', 1)
    if len(parts) != 2:
        raise ValueError(f"Surface must be 'var = expr', got: '{surface_str}'")

    dependent_var = parts[0].strip().lower()
    if dependent_var not in ('x', 'y', 'z'):
        raise ValueError(f"Dependent variable must be x, y, or z, got: '{dependent_var}'")

    tokens = tokenize(parts[1].strip())
    expr_tree = ExprParser(tokens).parse()

    free_vars = [v for v in ['x', 'y', 'z'] if v != dependent_var]
    return dependent_var, expr_tree, free_vars[0], free_vars[1]

def compute_initial_conditions(h_flat, v_flat, dependent_var, expr_tree, h_axis, v_axis):
    """Compute (x, y, z) initial conditions from 2D grid coords and surface rule.

    Args:
        h_flat, v_flat: Flattened grid coordinate arrays.
        dependent_var: Which variable the surface computes.
        expr_tree: Expression tree to evaluate.
        h_axis, v_axis: Names of the horizontal/vertical grid variables.

    Returns:
        (N, 3) array of [x, y, z] initial conditions.
    """
    variables = {h_axis: h_flat, v_axis: v_flat}
    dep_values = evaluate(expr_tree, variables)

    if np.isscalar(dep_values):
        dep_values = np.full_like(h_flat, dep_values)

    coords = {h_axis: h_flat, v_axis: v_flat, dependent_var: dep_values}
    return np.column_stack([coords['x'], coords['y'], coords['z']])

def get_surface_axes(surface_str):
    """Lightweight axis-label extraction (no full parse needed).

    Returns:
        surface_str: The original surface string.
        h_axis: Horizontal axis variable name.
        v_axis: Vertical axis variable name.
    """
    dep = surface_str.split('=')[0].strip().lower()
    free = [v for v in ['x', 'y', 'z'] if v != dep]
    return surface_str, free[0], free[1]


# --- Rotation Surface Support ---

_ROTATION_AXES = {
    'z': ('x', 'z'),  # h aligns with x at theta=0, v = z
    'x': ('y', 'x'),  # h aligns with y at theta=0, v = x
    'y': ('x', 'y'),  # h aligns with x at theta=0, v = y
}

def get_rotation_axes(rotation_axis):
    """Get the grid axis names for a rotation about the given axis.

    Returns:
        h_axis: Variable the radial coordinate aligns with at theta=0.
        v_axis: Variable along the rotation axis.
    """
    rotation_axis = rotation_axis.lower()
    if rotation_axis not in _ROTATION_AXES:
        raise ValueError(f"rotation_axis must be 'x', 'y', or 'z', got: '{rotation_axis}'")
    return _ROTATION_AXES[rotation_axis]


def compute_rotated_initial_conditions(h_flat, v_flat, rotation_axis, angle_deg):
    """Compute (x, y, z) initial conditions for a rotated plane.

    The plane contains the rotation axis and is rotated by angle_deg degrees
    from the default orientation.

    Args:
        h_flat: Flattened radial grid coordinates.
        v_flat: Flattened axis grid coordinates.
        rotation_axis: 'x', 'y', or 'z'.
        angle_deg: Rotation angle in degrees.

    Returns:
        (N, 3) array of [x, y, z] initial conditions.
    """
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    rotation_axis = rotation_axis.lower()
    if rotation_axis == 'z':
        x = h_flat * cos_t
        y = h_flat * sin_t
        z = v_flat
    elif rotation_axis == 'x':
        x = v_flat
        y = h_flat * cos_t
        z = h_flat * sin_t
    elif rotation_axis == 'y':
        x = h_flat * cos_t
        y = v_flat
        z = h_flat * sin_t
    else:
        raise ValueError(f"rotation_axis must be 'x', 'y', or 'z', got: '{rotation_axis}'")

    return np.column_stack([x, y, z])
