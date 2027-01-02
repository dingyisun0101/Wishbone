"""Spreadsheet view of the same Rust declarations as the Markdown catalogs."""
import csv
from io import StringIO
import re

GROUPS = ("Common usage", "Expert usage", "Developer usage")
COLUMNS = ("usage", "projected_frequency", "path", "kind", "description",
           "inputs", "output", "receiver_bounds", "declaration")
DAILY = set("""Scalar Real Complex F32 F64 Vector Matrix Tensor Family Index Axis IndexSet
    Runtime RuntimeConfig ResultIn scalar! Fill Values Flat Canonical ByIndex NEW_OBJ SAME_OBJ
    RandomStream Seed Normal Uniform Random TimeStep Particle Motion Mass Integrator Quantity
    new result_in finish read_component write_component scalar_multiplication scalar_addition
    componentwise_addition matrix_multiplication advance run join map""".split())


def audience(path, kind, bounds):
    """Classify by user task. A calculation inherits its operand's subject."""
    parts = path.split("::")
    name = parts[-1]
    subject = parts[1] if len(parts) > 2 else ""
    receiver = re.search(r"\bCalculation<(\w+)", bounds)
    if receiver:
        subject = "prelude" if receiver[1] in {"Vector", "Matrix", "Tensor", "Scalar", "Family",
                                              "T", "View", "ViewMut"} else "expert"
    if (kind in {"impl", "associatedtype"} or subject in {"types", "storage", "indexing"}
            or set(parts) & {"diagnostics", "calibration", "integrity", "region",
                             "ExecutionScope", "ManagedHost", "ResourceControl", "RuntimeOwner", "Sweep"}):
        return GROUPS[2], "Rare"
    physics = parts[0] == "wishbone_physics"
    common = (parts[1] in {"Result", "Error", "scalar!"}
              or subject == "prelude" or "parallel" in parts or (name in DAILY and not physics)
              or set(parts) & {"Runtime", "RuntimeConfig", "Quantity", "Status", "Population", "RandomStream", "Seed", "Motion",
                               "Mass", "TimeStep", "Integrator", "Particle"})
    if ("runtime" in parts and "statistics" in parts) or (subject in {"realtime", "spatial", "serialization", "graph", "statistics", "analysis"}
            or (physics and subject in {"network", "discrete", "thermal", "interactions", "fields"})):
        common = False
    if not common:
        return GROUPS[1], "Occasional"
    return GROUPS[0], "Frequent" if name in DAILY else "Occasional"


def arguments(signature):
    """Find the argument list after generics, including nested callback types."""
    depth = 0
    start = None
    for i, ch in enumerate(signature):
        if start is None:
            if ch == "<":
                depth += 1
            elif ch == ">" and signature[i-1] != "-":
                depth -= 1
            elif ch == "(" and depth == 0:
                start, depth = i + 1, 1
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if not depth:
                output = re.split(r"\s+where\b", signature[i+1:].strip())[0]
                return signature[start:i].strip() or "None", output.removeprefix("->").strip().rstrip(";") or "()"
    raise ValueError(f"Cannot identify arguments in {signature}")


def io_fields(path, kind, declaration):
    if kind in {"method", "fn"}:
        return arguments(declaration)
    if kind == "macro":
        return "Domain, dtype and component expressions or bits", "Scalar in the declared domain and dtype"
    if kind == "impl":
        return "See trait bounds", declaration
    if kind == "reexport":
        return "See original declaration", declaration
    if kind in {"structfield", "variant"}:
        owner = path.rsplit("::", 1)[0]
        if kind == "structfield":
            return owner, declaration.partition(":")[2].strip() or declaration
        return re.sub(r"^\w+\s*", "", declaration) or "None", owner
    if kind in {"constant", "associatedconstant"}:
        return "None", declaration.partition(":")[2].split(" = ")[0].strip().rstrip(";") or declaration
    if kind == "type":
        return "Type parameters", declaration.partition("=")[2].strip().rstrip(";") or declaration
    if kind == "struct" and re.search(r"\(\s*pub ", declaration):
        return arguments(declaration)[0].replace("pub ", ""), path
    return "Not callable", path


def row(kind, path, declaration, bounds="", brief=""):
    declaration = " ".join(declaration.split())
    group, frequency = audience(path, kind, bounds)
    inputs, output = io_fields(path, kind, declaration)
    name = path.split("::")[-1]
    if not brief:
        if kind == "impl":
            brief = f"Trait implementation for {name}. " + declaration.split(" for ")[0]
        elif kind == "reexport":
            brief = f"Exposes {declaration} through this import."
        else:
            brief = f"{kind.capitalize()} {name} in {bounds or path.rpartition('::')[0]}."
    return (group, frequency, path, kind, " ".join(brief.split()), inputs, output, bounds, declaration)


def contents(rows):
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(sorted(rows, key=lambda r: (GROUPS.index(r[0]), r[2], r[3], r[7], r[8])))
    return stream.getvalue()


def emit(target, rows, check):
    data = contents(rows)
    if check:
        if not target.exists() or target.read_bytes() != data.encode():
            raise SystemExit(f"Regenerate {target}")
    else:
        target.write_bytes(data.encode())
