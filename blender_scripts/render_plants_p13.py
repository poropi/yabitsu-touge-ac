"""Render the P13 comparisons. The bridge and roof reproduce P07's lighting."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yabitsu import plants_std_preview as drawing


def main():
    scratch, out, edition, setup = sys.argv[sys.argv.index("--") + 1:]
    scratch, out = Path(scratch), Path(out)
    load = drawing.load_scene

    def lighting(folder, collection):
        if folder.name == "common":
            scene = bpy.context.scene
            if setup == "bridge":
                scene.view_settings.exposure = .4
                scene.view_settings.look = "AgX - Medium High Contrast"
                tree = scene.world.node_tree
                sky = tree.nodes["Background"]
                tree.links.remove(sky.inputs[0].links[0])
                rays = tree.nodes.new("ShaderNodeLightPath")
                mix = tree.nodes.new("ShaderNodeMixRGB")
                mix.inputs[1].default_value = (.13, .145, .16, 1)
                mix.inputs[2].default_value = (.36, .56, .88, 1)
                tree.links.new(rays.outputs["Is Camera Ray"], mix.inputs[0])
                tree.links.new(mix.outputs[0], sky.inputs[0])
                sky.inputs[1].default_value = 1.
                fill = bpy.data.lights.new("橋の南側からの補助光", "SUN")
                fill.energy = 1.3
                fill.use_shadow = False
                obj = bpy.data.objects.new(fill.name, fill)
                collection.objects.link(obj)
                obj.rotation_euler = Vector((-.27, .76, -.52)).to_track_quat("-Z", "Y").to_euler()
            elif setup == "roof":
                scene.view_settings.exposure = 1.15
                bpy.data.lights["太陽"].energy = 2.7
                bpy.data.lights["日陰の補助光"].energy = .95
        return load(folder, collection)

    drawing.load_scene = lighting
    drawing.blender(scratch, scratch / "cameras.json", out, edition, 12 if setup == "bridge" else 8)


if __name__ == "__main__":
    main()
