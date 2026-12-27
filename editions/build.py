"""Build the historical two-player search extensions. Run from the repository root."""
import sys,os,subprocess,sysconfig,hashlib,json
from pathlib import Path
import pybind11
here=Path(__file__).resolve().parent
root=here.parent
src=here/'src'
az=Path(os.environ.get('AZUL_ROOT',root/'.deps/azul-alpha-zero/include')).resolve()
pins={'engine.hpp':'57a6403b5bd4876fb3233f9977239863657fb18d','factory_symmetry.hpp':'811281d3b44eb7476fbc73be5ff8418df4037b89','search.hpp':'19cbcce51b35a32d22f34ea251a430587895ea69'}
if sys.version_info[:2]!=(3,11):raise SystemExit('Use Python 3.11')
for name,oid in pins.items():
    content=(az/'azul'/name).read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()!=oid:raise ValueError('Wrong header '+name)
temp=root/'.deps'/'duels'
temp.mkdir(exist_ok=True,parents=True)
if os.name=='nt':
    import ziglang
    cc=[Path(ziglang.__file__).parent/'zig.exe','c++']
    libs=[Path(sys.base_prefix)/'libs/python311.lib']
    os.environ.setdefault('ZIG_GLOBAL_CACHE_DIR',str(temp/'global'))
    os.environ.setdefault('ZIG_LOCAL_CACHE_DIR',str(temp/'local'))
else:
    cc=[os.environ.get('CXX','c++'),'-fPIC']
    libs=['-undefined','dynamic_lookup'] if sys.platform=='darwin' else []
known={d.name for d in src.iterdir() if d.is_dir() and (d/(d.name+'.cpp')).is_file()}
for key in sys.argv[1:] or sorted(known):
    if key not in known:raise SystemExit('Available modules: '+', '.join(sorted(known)))
    d=src/key
    work=temp/key
    work.mkdir(exist_ok=True)
    if (d/'changes.json').exists():
        code=(az/'azul/search.hpp').read_text('utf8').splitlines(keepends=True)
        for i,j,s in reversed(json.loads((d/'changes.json').read_bytes())):code[i:j]=[s]
        (work/'search.hpp').write_text(''.join(code),encoding='utf8')
    target=work/(key+sysconfig.get_config_var('EXT_SUFFIX'))
    args=['-ffp-contract=fast'] if key=='free45' else []
    print('Building',key,flush=True)
    subprocess.run([*cc,'-std=c++20','-O3','-DNDEBUG','-g0','-shared',*args,
        '-I',work,'-I',src,'-I',az,'-I',az/'azul','-I',pybind11.get_include(),
        '-I',sysconfig.get_path('include'),d/(key+'.cpp'),*libs,'-o',target],check=True)
    subprocess.run([sys.executable,'-c',f'import {key}'],cwd=work,check=True)
    target.replace(here/target.name)
