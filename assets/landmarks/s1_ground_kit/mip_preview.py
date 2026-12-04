"""20 m以遠で配布DDSに格納した縮小段を確実に通すための撮影用ノード。"""
from pathlib import Path
import struct
import bpy


def extract(source,out,level):
    data=source.read_bytes()
    height,width,_,_,count=struct.unpack_from("<5I",data,12)
    block=8 if data[84:88]==b"DXT1" else 16
    if level>=count:
        raise ValueError(source)
    offset=128
    def bytes_per_image(w,h):
        return max(1,(w+3)//4)*max(1,(h+3)//4)*block
    for _ in range(level):
        offset+=bytes_per_image(width,height)
        width,height=max(1,width//2),max(1,height//2)
    head=bytearray(data[:128])
    struct.pack_into("<3I",head,12,height,width,bytes_per_image(width,height))
    struct.pack_into("<I",head,28,count-level)
    out.write_bytes(head+data[offset:])
    return width,height


def embedded_mips(folder):
    folder.mkdir(exist_ok=True)
    bound={}
    for mat in bpy.data.materials:
        if "ac_spec" not in mat or not mat.node_tree: continue
        tree=mat.node_tree
        nodes=tree.nodes
        wire=tree.links.new
        targets=[n for n in nodes if n.type=="TEX_IMAGE" and n.image]
        dist=nodes.new("ShaderNodeCameraData")
        factor=nodes.new("ShaderNodeMapRange")
        factor.inputs["From Min"].default_value=18.
        factor.inputs["From Max"].default_value=20.
        wire(dist.outputs["View Distance"],factor.inputs["Value"])
        for tex in targets:
            source=Path(bpy.path.abspath(tex.image.filepath))
            if source.stem=="ground_maps": continue
            level=3 if source.name.startswith("micro_") else 2
            dest=folder/f"m{level}_{source.name}"
            if source.name not in bound:
                w,h=extract(source,dest,level)
                bound[source.name]=dict(level=level,size=[w,h])
            mip=nodes.new("ShaderNodeTexImage")
            mip.image=bpy.data.images.load(str(dest),check_existing=True)
            mip.image.colorspace_settings.name=tex.image.colorspace_settings.name
            mip.image.alpha_mode=tex.image.alpha_mode
            if tex.inputs[0].is_linked: wire(tex.inputs[0].links[0].from_socket,mip.inputs[0])
            for channel in ("Color","Alpha"):
                src=tex.outputs[channel]
                dest_sockets=[edge.to_socket for edge in src.links]
                if not dest_sockets: continue
                mix=nodes.new("ShaderNodeMixRGB")
                wire(factor.outputs[0],mix.inputs[0])
                wire(src,mix.inputs[1])
                wire(mip.outputs[channel],mix.inputs[2])
                for inp in dest_sockets: wire(mix.outputs[0],inp)
    return bound
