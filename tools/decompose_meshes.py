# Convex decomposition of the concave robot meshes (CoACD) -> custom_env/assets/collision/<mesh>_<i>.stl
# Needs: pip install coacd trimesh. Run: python tools/decompose_meshes.py
import coacd, trimesh, numpy as np, os, sys
A=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","custom_env","assets"); out=os.path.join(A,"collision"); os.makedirs(out,exist_ok=True)
for name in ["part_1","arm5","arm4","arm3","arm2","arm1"]:
    tm=trimesh.load(os.path.join(A,name+".stl"), force="mesh")
    parts=coacd.run_coacd(coacd.Mesh(tm.vertices,tm.faces), threshold=0.03, max_convex_hull=12, preprocess_resolution=50)
    hv=0
    for i,(v,f) in enumerate(parts):
        p=trimesh.Trimesh(v,f); hv+=p.volume; p.export(os.path.join(out,f"{name}_{i}.stl"))
    print(name, len(parts), "pieces, volume", round(hv*1e6), "cm3 vs mesh", round(tm.volume*1e6), flush=True)
