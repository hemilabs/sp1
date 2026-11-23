"""T4: does memguard treat a process named sp1-gpu-server* (outside any target/ dir) as a candidate?
Loads only memguard's candidate-selection code (no daemon, no signals): imports, constants and
candidates(). usage: python3 -I mg_candidates.py <memguard file> <pid>..."""
import ast, sys
src = open(sys.argv[1]).read()
keep = {'GIB', 'E', 'ONLY', 'SAFE', 'PREFIXES', 'UID', 'ME', '_lib', '_pathbuf'}
mod = ast.parse(src); body = []
for n in mod.body:
    if isinstance(n, ast.Import): body.append(n)
    elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep for t in n.targets): body.append(n)
    elif isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ('exe_path', 'rusage', 'candidates', '_RUsage'): body.append(n)
g = {}
exec(compile(ast.Module(body=body, type_ignores=[]), sys.argv[1], 'exec'), g)
pids = {c[2]: c[5] for c in g['candidates']()}
for p in sys.argv[2:]:
    print(f'pid {p}: {"CANDIDATE" if int(p) in pids else "not a candidate"} {pids.get(int(p), "")}')
