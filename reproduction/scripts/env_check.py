import os, sys, platform, subprocess, json, importlib
print("== python ==")
print(sys.version)
print("executable:", sys.executable)
print("== platform ==")
print(platform.platform())
print("CPU:", platform.processor())
try:
    print("nproc:", os.cpu_count())
except Exception as e:
    print(e)
print("== ffmpeg ==")
print(subprocess.run(["ffmpeg","-version"],capture_output=True,text=True).stdout.splitlines()[0])
print("== imports ==")
for mod in ["numpy","scipy","matplotlib","casadi","skimage","nbclient","nbconvert","ipykernel"]:
    m=importlib.import_module(mod)
    print(mod, getattr(m,"__version__","?"))
from skimage.measure import find_contours
print("skimage.measure.find_contours OK")
print("== Model_Parameters.mat ==")
from scipy.io import loadmat
mp=loadmat(os.path.join("Implementation/CASE_1_ISAMPC_SIM/Model_Parameters.mat"))
print("top-level keys:", [k for k in mp.keys() if not k.startswith("__")])
M=mp["Model_Parameters"][0,0]
print("Model_Parameters fields:", list(M.dtype.names))
for name in M.dtype.names:
    v=M[name]
    print(" ", name, getattr(v,"shape",None), getattr(v,"dtype",None))
print("== CasADi/IPOPT minimal NLP ==")
import casadi
x=casadi.SX.sym("x")
opti=casadi.Opti()
v=opti.variable()
opti.minimize((v-1)**2)
opti.subject_to(v>=0)
print("-- MA57 explicit test --")
try:
    opti.solver("ipopt", {"ipopt.print_level":0,"print_time":False,"ipopt.linear_solver":"ma57"})
    sol=opti.solve()
    print("MA57 solve OK:", sol.value(v))
except Exception as e:
    print("MA57 FAILED:", type(e).__name__, str(e))
print("-- default linear solver test --")
opti2=casadi.Opti()
v2=opti2.variable()
opti2.minimize((v2-1)**2)
opti2.subject_to(v2>=0)
opti2.solver("ipopt", {"ipopt.print_level":0,"print_time":False})
sol2=opti2.solve()
print("default solve OK:", sol2.value(v2))
fn=opti2.to_function("f",[],[v2])
try:
    r=fn()
    print("to_function call OK:", r)
except Exception as e:
    print("to_function call err:", e)
st=fn.stats()
print("Function.stats() keys:", sorted(st.keys()))
for key in ["return_status","success","iter_count","t_wall_total","unified_return_status"]:
    print(f"  stats[{key}] =", st.get(key,"<missing>"))
print("-- default linear solver banner (ipopt.print_level=5) --")
import io, contextlib
opti3=casadi.Opti(); v3=opti3.variable(); opti3.minimize((v3-1)**2); opti3.subject_to(v3>=0)
opti3.solver("ipopt", {"ipopt.print_level":5,"print_time":False})
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    opti3.solve()
for line in buf.getvalue().splitlines():
    if "linear solver" in line.lower():
        print(line)
