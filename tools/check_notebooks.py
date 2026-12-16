"""Validate notebook contents and simulate the preflight failure path without a GPU."""
import json,os,sys,nbformat,tempfile,zipfile
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
for path in (root/'notebooks').glob('*.ipynb'):
    book=nbformat.read(path,4)
    nbformat.validate(book)
    env={}
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        for cell in book.cells:
            if cell.cell_type!='code': continue
            code=compile(cell.source,str(path),'exec')
            if 'def execute(command)' in cell.source:
                with patch('subprocess.Popen',side_effect=RuntimeError('simulated setup failure')),patch('traceback.print_exc'):
                    exec(code,env)
            else:
                exec(code,env)
        for p in env['ROOT'].rglob('*'):
            if p.is_file():
                assert p.read_bytes()==(root/p.relative_to(env['ROOT'])).read_bytes()
        with zipfile.ZipFile(env['archive']) as z:
            assert json.loads(z.read('notebook.json'))['status']=='failed'
        os.chdir(root)
        import shutil
        shutil.rmtree(env['ROOT'])
    print('OK',path.name)
