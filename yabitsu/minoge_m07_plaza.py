"""蓑毛化粧処の庭と折り返し場。座標は M01 の写真校正と同じ東・北 m。"""
import numpy as np

from . import geo

ORIGIN = np.asarray(geo.to_local(35.41571, 139.2285))


def h14_transform():
    """Two photographed gable ends constrain the bearing. Preserve M06 roof elevation."""
    old_center = ORIGIN + [-17.7278, -18.6381]
    new_center = ORIGIN + [-20.94, -19.86]
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    return rotation, np.r_[new_center - rotation[:2, :2] @ old_center, 0.]


def _yard_height():
    from . import kn5_patch
    from .minoge_m02_ground import WORK
    from .minoge_m02_stage import MODEL
    from .kominoge_t04_placement import Height

    tris = []
    with kn5_patch.open_flat(WORK / "build_m06.finish" / "yabitsu" / MODEL) as flat:
        for node in flat.nodes.values():
            if node.name.startswith("1ROAD_m06_yard"):
                verts, faces = node.mesh(flat.data)
                tris.append(kn5_patch.world_vertices(verts)[faces])
    return Height(np.concatenate(tris))


def _materials(manifest):
    from PIL import Image, ImageDraw
    from . import config, kn5

    textures = config.PROJECT_ROOT / "assets/landmarks/minoge_around/textures"
    for key, filename, alpha in (
        ("hedge", "m03_clip", None), ("twig", "m03_crown", .28),
        ("broad", "m03_broadleaf", .28), ("pine", "m03_needles", .28),
    ):
        name = "m07_plaza_" + key
        with Image.open(textures / (filename + ".png")) as src:
            rgba = np.array(src.convert("RGBA"))
        # The real hedge is in the shade. Keep the individual bright shoots.
        if key == "hedge":
            rgba[:, :, :3] = np.clip(rgba[:, :, :3] * [.85, .80, .86] + [1, 1, 7], 0, 255)
        image = Image.fromarray(rgba)
        if key == "hedge":
            # The hedge repeats every 68 cm. Add overlapping 8–28 mm leaves
            # in clumps so their highlights are irregular, even between sprays.
            texture_rng = np.random.default_rng(7162)
            paint = ImageDraw.Draw(image)
            w,h = image.size
            for _ in range(440):
                cx,cy = texture_rng.uniform(0,w),texture_rng.uniform(0,h)
                heading = texture_rng.uniform(0,2*np.pi)
                group_shade = texture_rng.uniform(.82,1.28)
                for _ in range(texture_rng.integers(6,16)):
                    x,y = np.array([cx,cy]) + texture_rng.normal(0,22,2)
                    angle = heading+texture_rng.normal(0,.62)
                    vec = texture_rng.uniform(5.,14.)*np.array([np.cos(angle),np.sin(angle)])
                    across = np.array([-vec[1],vec[0]])*texture_rng.uniform(.32,.54)
                    at = np.array([x%w,y%h])
                    leaf = [at-vec,at-.30*vec+across,at+.40*vec+.85*across,
                            at+vec,at+.45*vec-.77*across,at-.44*vec-.92*across]
                    rgb = tuple((np.array([62.,81.,51.])*group_shade*
                                 texture_rng.uniform(.71,1.20)).astype(int))
                    paint.polygon([tuple(q) for q in leaf],fill=(*rgb,255))
        else:
            # Use foliage only on the outer twigs. An irregular, tapered edge
            # keeps the cut-off midsection of the original branch from showing
            # as a straight edge in the sky, at any viewing angle.
            cluster = image.crop((0,0,image.width,int(image.height*.70))).resize((256,256),Image.Resampling.LANCZOS)
            leaves = np.array(cluster)
            yy,xx = np.mgrid[-1:1:256j,-1:1:256j]
            angle = np.arctan2(yy,xx)
            radius = np.hypot(xx,yy)
            fade = np.clip((.93+.052*np.sin(7*angle)+.039*np.cos(13*angle)-radius)/.18,0,1)
            leaves[:,:,3] = np.uint8(leaves[:,:,3]*fade)
            crown_name = "m07_plaza_tree_twig" if key=="twig" else name
            (manifest.root / (crown_name+".dds")).write_bytes(kn5.dds_bytes(Image.fromarray(leaves),alpha_ref=alpha))
            manifest.add_material(crown_name,texture=crown_name+".dds",alpha=True,two_sided=True,alpha_ref=alpha)
            if key!="twig":
                continue
        (manifest.root / (name + ".dds")).write_bytes(kn5.dds_bytes(image, alpha_ref=alpha))
        manifest.add_material(name, texture=name + ".dds", alpha=bool(alpha),
                              two_sided=bool(alpha), alpha_ref=alpha)
    # A small leafy shoot rather than a whole crown: individual leaves stand
    # proud of the trimmed face and catch the light from different directions.
    shoot = Image.new("RGBA", (192, 192))
    draw = ImageDraw.Draw(shoot)
    rng = np.random.default_rng(7161)
    for tilt in (-.74, -.13, .58):
        foot = np.array([91.,172.])
        direction = np.array([np.sin(tilt),-np.cos(tilt)])
        normal = np.array([-direction[1],direction[0]])
        tip = foot + direction * 126
        draw.line([tuple(foot),tuple(tip)], fill=(82,77,42,255),width=3)
        for step in range(1,9):
            for sign in (-1.,1.):
                base = foot + direction*(13.*step+rng.uniform(-3.,3.))
                blade = direction*rng.uniform(10.,14.) + sign*normal*rng.uniform(7.,14.)
                spread = np.array([-blade[1],blade[0]])*rng.uniform(.30,.41)
                ring = [base,base+.28*blade+spread*.72,base+.57*blade+spread,
                        base+blade,base+.59*blade-spread,base+.29*blade-spread*.75]
                level = rng.uniform(.77,1.18)
                rgb = tuple((level*np.array([95.,125.,62.])).astype(int))
                draw.polygon([tuple(t) for t in ring],fill=(*rgb,255))
    # Preserve the spray silhouette. Match the mean reflectance of the core
    # and vary the colour within each leaf, so crossed stems do not read as
    # a repeated light chevron against a dark wall.
    rgba = np.array(shoot)
    with Image.open(textures / "m03_clip.png") as clip:
        grain = np.asarray(clip.convert("L").resize(shoot.size), float)
    grain = np.clip((grain - grain.mean()) / max(grain.std(), 1), -2.6, 2.6)
    rgba[:, :, :3] = np.clip([43.,55.,35.] + grain[:, :, None]*[7.,9.,5.],0,255)
    shoot = Image.fromarray(rgba)
    name = "m07_plaza_shoot"
    (manifest.root / (name + ".dds")).write_bytes(kn5.dds_bytes(shoot,alpha_ref=.27))
    manifest.add_material(name,texture=name+".dds",alpha=True,two_sided=True,alpha_ref=.27)
    for key, color in (("wood", (.34, .32, .27)), ("picket", (.78, .80, .76)),
                       ("grate", (.32, .34, .34)), ("slot", (.105, .115, .112)),
                       ("curb", (.46, .46, .42))):
        manifest.add_material("m07_plaza_" + key, color=color)

    # Patchy paint in the two generations of photographs exposes the asphalt.
    # Keep weathering transparent so the single continuous M06 yard is visible.
    rng = np.random.default_rng(7016)
    from scipy.ndimage import gaussian_filter
    for key, color, coverage in (("white", [203, 201, 185], .77), ("ochre", [191, 173, 121], .78)):
        n = 128
        wear = gaussian_filter(rng.normal(size=(n, n)), 1.7, mode="wrap")
        wear = wear / wear.std() * .68 + rng.normal(size=(n, n)) * .58
        grit = rng.normal(0, 8, (n, n, 1))
        rgba = np.empty((n, n, 4), np.uint8)
        rgba[:, :, :3] = np.clip(np.asarray(color) + grit, 0, 255)
        rgba[:, :, 3] = (wear > np.quantile(wear, 1-coverage)) * 255
        name = "m07_plaza_" + key
        (manifest.root / (name + ".dds")).write_bytes(kn5.dds_bytes(Image.fromarray(rgba), alpha_ref=.3))
        manifest.add_material(name, texture=name + ".dds", alpha=True, alpha_ref=.3)


def _path(points, step):
    """Interpolate equally along the measured plan rather than along pixel coordinates."""
    points = np.asarray(points, dtype=float)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    at = np.unique(np.r_[lengths, np.arange(0., lengths[-1], step)])
    return np.stack([np.interp(at, lengths, axis) for axis in points.T], axis=1), at


def _hedge(parts, height, rng):
    # Map the visible root/curb junctions in terminal_reverse and shelter_front
    # onto the calibrated yard. The branches are on the garden side of that line.
    border, along = _path([[-7.85, -14.42], [-9.20, -13.72], [-11.9, -12.45],
                           [-13.85, -11.58], [-16.95, -10.32], [-19.12, -9.45]], .34)
    tangent = np.gradient(border, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    inward = np.c_[-tangent[:, 1], tangent[:, 0]]
    crown = border + .48 * inward
    ground = height(ORIGIN + border)
    # A clipped hedge rises behind the blue bins, taller at the WC end.
    high = ground + np.interp(along, [0., 2.1, 7., along[-1]], [1.04, 1.31, 1.47, 1.61])
    high += .045*np.sin(along*1.8) + rng.uniform(-.035, .035, len(along))
    profile = []
    for lateral, dz in ((-.28, -.025), (-.46, .17), (-.49, -.24), (-.38, -.045),
                        (0., 0.), (.39, -.055), (.53, -.24), (.50, .13), (.29, -.025)):
        xy = ORIGIN + crown + (lateral + rng.uniform(-.035,.035,len(crown)))[:, None] * inward
        elevation = height(xy) + dz if dz in (-.025, .17, .13) else high + dz
        profile.append(np.c_[xy, elevation])
    for i in range(len(crown)-1):
        for j in range(len(profile)-1):
            vertices = [profile[j][i], profile[j][i+1], profile[j+1][i+1], profile[j+1][i]]
            scale = .68
            tex = [[along[k]/scale, point[2]/scale] for k, point in
                   zip([i,i+1,i+1,i],vertices)]
            if 2 < j < 6:
                tex = [(point[:2]/scale).tolist() for point in vertices]
            parts.quad("hedge", vertices, tex)
    for i in (0,len(crown)-1):
        for j in range(1,len(profile)-1):
            pts = [profile[0][i],profile[j][i],profile[j+1][i]]
            if i != 0:
                pts = pts[::-1]
            parts.tri("hedge", pts, [p[[0,2]]/.68 for p in pts])
    # Scatter short sprays around the clipped rim to break its outline.
    uv = [[0,0],[1,0],[1,1],[0,1]]
    for i in range(0,len(crown),2):
        pos = ORIGIN + crown[i] - .39*inward[i]
        z = high[i] - .09
        u = np.r_[tangent[i]*rng.uniform(.11,.19),.03]
        v = np.r_[inward[i]*.04,.115]
        base = np.r_[pos,z]
        parts.quad("twig",[base-u-v,base+u-v,base+u+v,base-u+v],uv)
    # Paired sprays sit just outside the front profile; a few bend across the
    # pruning line. Vary depth, inclination and height to avoid a continuous
    # rectangular band even when the wall is seen from very close to the bins.
    for i, span in enumerate(np.diff(along)):
        for level in np.arange(.13,1.02,.17):
            for dx in np.arange(.04,span+.01,.14):
                t = np.clip((dx+rng.uniform(-.05,.05))/span,0.,1.)
                pos = (1-t)*border[i]+t*border[i+1]
                foot = (1-t)*ground[i]+t*ground[i+1]
                crest = (1-t)*high[i]+t*high[i+1]
                fraction = np.clip(level+rng.uniform(-.06,.06),.06,1.05)
                # At the crown the front rolls back from the vertical face.
                margin = .13 if fraction>.92 else 0.
                xy = ORIGIN + pos + inward[i]*(margin-rng.uniform(.015,.085))
                base = np.r_[xy,foot+(crest-foot)*fraction]
                angle = rng.uniform(-.7,.7)
                u = np.r_[tangent[i]*rng.uniform(.075,.14),.033*np.sin(angle)]
                lean = .045 if fraction<.90 else -.055
                v = np.r_[inward[i]*lean+tangent[i]*np.sin(angle)*.09,rng.uniform(.08,.15)]
                parts.quad("shoot",[base-u-v,base+u-v,base+u+v,base-u+v],uv)
    return float(along[-1])


def _twig_segment(parts, a, b, start_radius, end_radius, sides=6):
    """A tapered branch; ring orientation stays stable on near-horizontal limbs."""
    heading = b-a
    heading /= np.linalg.norm(heading)
    reference = [0.,0.,1.] if abs(heading[2]) < .9 else [1.,0.,0.]
    right = np.cross(heading,reference)
    right /= np.linalg.norm(right)
    normal = np.cross(heading,right)
    angles = np.linspace(0.,2*np.pi,sides+1)
    radial = np.cos(angles)[:,None]*right + np.sin(angles)[:,None]*normal
    for i in range(sides):
        v = [a+start_radius*radial[i],a+start_radius*radial[i+1],
             b+end_radius*radial[i+1],b+end_radius*radial[i]]
        parts.quad("wood",v,[[0,0],[1,0],[1,1],[0,1]])


def _trees(parts, height):
    # The same eight rooted trees appear above the cut hedge. Photographs show
    # bent, tapering stems with clusters on the outer twigs and visible gaps
    # between the pruned tiers, especially through the WC's southern doorway.
    trees = [((-8.48,-16.25),3.5,.79,"broad"), ((-10.33,-16.14),3.05,.72,"pine"),
             ((-12.37,-15.37),4.03,.83,"pine"), ((-13.88,-14.24),5.74,1.04,"twig"),
             ((-15.15,-13.25),4.84,.94,"broad"), ((-16.84,-12.51),4.52,.88,"twig"),
             ((-18.16,-11.83),4.4,.90,"pine"), ((-19.6,-11.02),3.58,.86,"broad")]
    for index,(at,tall,spread,leaf) in enumerate(trees):
        rng = np.random.default_rng(73101+index)
        xy = ORIGIN + at
        root = np.r_[xy,float(height(xy[None])[0])-.018]
        bend = rng.uniform(0,2*np.pi)
        lean = np.array([np.cos(bend),np.sin(bend)])
        side = np.array([-lean[1],lean[0]])
        tiers = np.array([0.,.27,.43,.61,.77,.93])
        tiers[1:5] += rng.uniform(-.037,.037,4)
        joints = []
        for t in tiers:
            offset = lean*(.20*t+.18*np.sin(t*5.1)) + side*.13*np.sin(t*7.)
            joints.append(root + np.r_[offset,t*tall])
        radius = np.interp(tiers,[0.,.45,.80,.93],[.044,.032,.017,.006])*tall/4.7
        for i in range(len(joints)-1):
            _twig_segment(parts,joints[i],joints[i+1],radius[i],radius[i+1])
        for i,top in enumerate(joints[1:],1):
            # The pruning pads lean outward at the lower tiers and turn upward
            # near the leader. Split each scaffold and put leaves on both tips.
            count = 2 if i in (1,5) else 3
            twist = index*.93 + i*2.40 + rng.uniform(-.35,.35)
            for j in range(count):
                angle = twist + j*2*np.pi/count
                direction = np.array([np.cos(angle),np.sin(angle)])
                across = np.array([-direction[1],direction[0]])
                reach = spread*(.36 if i==5 else rng.uniform(.53,.92))
                lift = rng.uniform(.08,.20)*tall*(.70 if leaf=="pine" else .92)
                knee = top + np.r_[.47*reach*direction,.32*lift]
                tip = top + np.r_[reach*direction,lift]
                _twig_segment(parts,top,knee,radius[i]*.61,.0105,sides=5)
                _twig_segment(parts,knee,tip,.0105,.003,sides=5)
                for sign in (-1.,1.):
                    fork = tip + np.r_[across*sign*reach*.28+direction*.06,.14*lift]
                    _twig_segment(parts,knee,fork,.0065,.002,sides=4)
                    for theta in (angle+.54*sign,angle+1.64*sign):
                        u = np.r_[np.array([np.cos(theta),np.sin(theta)])*
                                  spread*rng.uniform(.31,.51),rng.uniform(-.06,.06)]
                        h = tall*rng.uniform(.049,.084)
                        v = np.r_[.045*direction,h]
                        center = fork + [0.,0.,h*.50]
                        parts.quad("tree_twig" if leaf=="twig" else leaf,[center-u-v,center+u-v,center+u+v,center-u+v],
                                   [[0,0],[1,0],[1,1],[0,1]])
    return len(trees)


def _fence(parts, height):
    # The cream railing flanks the L-shaped edge of the neighbour's entrance.
    corners = np.array([[-3.93,-13.46],[-6.17,-13.19],[-7.25,-16.23],[-7.02,-18.11]])
    runs = []
    for a,b in zip(corners[:-1],corners[1:]):
        direction = b-a
        length = np.linalg.norm(direction)
        direction /= length
        normal = np.array([-direction[1],direction[0]])
        stems = np.linspace(0.,length,1+int(round(length/.14)))
        centers = ORIGIN+a+stems[:,None]*direction
        # The narrow masonry sill is cast directly against the compound edge.
        outer = np.stack((centers-.082*normal,centers+.082*normal),axis=1)
        low = height(outer.reshape(-1,2)).reshape(-1,2)-.015
        crest = height(centers) + .17
        for i in range(len(centers)-1):
            for j in range(2):
                corners_xyz = [np.r_[outer[i,j],low[i,j]],np.r_[outer[i+1,j],low[i+1,j]],
                               np.r_[outer[i+1,j],crest[i+1]],np.r_[outer[i,j],crest[i]]]
                if j==1: corners_xyz = corners_xyz[::-1]
                parts.quad("curb",corners_xyz,[[0,0],[1,0],[1,1],[0,1]])
            parts.quad("curb",[np.r_[outer[i,0],crest[i]],np.r_[outer[i+1,0],crest[i+1]],
                               np.r_[outer[i+1,1],crest[i+1]],np.r_[outer[i,1],crest[i]]],
                       [[0,0],[1,0],[1,1],[0,1]])
        for i,(xy,base) in enumerate(zip(centers,crest)):
            if i == len(centers)-1 and len(runs) < len(corners)-2: continue
            heavy = i%10==0 or i==len(centers)-1
            parts.cyl("picket",np.r_[xy,base-.01],np.r_[xy,base+.79+heavy*.045],
                      .023 if heavy else .014,seg=5)
        for rail in (.12,.64):
            for i in range(len(centers)-1):
                parts.cyl("picket",np.r_[centers[i],crest[i]+rail],
                          np.r_[centers[i+1],crest[i+1]+rail],.016,seg=5)
        runs.append(length)
    return float(sum(runs))


def _grates(parts, height):
    # Each cut-out has a dark recess, a metal frame and real crossing slats.
    # The two calibrated sources show the covers separately along the same drain.
    axis = np.array([-.91,.415]); axis /= np.linalg.norm(axis)
    side = np.array([-axis[1],axis[0]])
    for x,y,length,width in ((-11.47,-11.95,.40,.33),(-13.25,-10.10,.54,.25)):
        center = ORIGIN + [x,y]
        def plate(mat,x0,x1,y0,y1,offset):
            xy = np.array([center+a*axis+b*side for a,b in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))])
            parts.quad(mat,np.c_[xy,height(xy)+offset],[[0,0],[1,0],[1,1],[0,1]])
        lo,hi = -.5*length,.5*length
        a,b = -.5*width,.5*width
        plate("slot",lo-.018,hi+.018,a-.018,b+.018,.006)
        for edge in (a,b): plate("grate",lo,hi,edge-.012,edge+.012,.011)
        for edge in (lo,hi): plate("grate",edge-.013,edge+.013,a,b,.011)
        for cross in np.linspace(lo+.035,hi-.035,12):
            plate("grate",cross-.0055,cross+.0055,a,b,.009)
        for cross in np.linspace(a+.04,b-.04,4):
            plate("grate",lo,hi,cross-.004,cross+.004,.010)


def _paint(parts, floor):
    # Stations were back-projected from the painted line centre on the 2017
    # terminal_inside/shop_inside and 2025 terminal_middle/shelter/return_bus.
    stripes = [
        ("white", .109, [(-10.047,-4.728),(-10.070,-3.827),(-10.062,-3.044),
                         (-10.020,-2.454),(-9.900,-1.653),(-9.683,-.702),
                         (-9.487,.213),(-8.798,2.430),(-7.844,3.036)]),
        # This stripe enters the LEFT edge and continues below the BOTTOM
        # edge of shop_inside. The end of the pale yellow border exits RIGHT.
        # The photographed gutter is slightly higher in the frame than M06's;
        # restrict its ends to the existing yard, including the strip width.
        ("white", .097, [(-3.125,-.362),(-3.490,-1.589),(-3.775,-2.706),
                         (-4.003,-3.285),(-4.551,-4.265),(-4.997,-5.048),(-5.423,-5.809),
                         (-6.394,-7.366),(-6.982,-8.299),(-7.352,-8.901)]),
        ("white", .105, [(-6.25,.36),(-4.89,-.63)]),
        ("ochre", .105, [(-.25,-2.68),(-1.059,-4.813),(-2.919,-7.475),
                         (-5.118,-9.727),(-5.945,-10.605),(-6.498,-11.220),(-6.673,-11.443)]),
        ("ochre", .103, [(-2.919,-7.475),(.377,-7.864),(5.336,-8.746),(7.562,-9.328)]),
    ]
    distances = {"white":0., "ochre":0.}
    for color,width,path in stripes:
        centers, station = _path(path,.11)
        heading = np.gradient(centers,axis=0)
        heading /= np.linalg.norm(heading,axis=1)[:,None]
        across = np.c_[-heading[:,1],heading[:,0]]*width*.5
        xy = ORIGIN + np.stack((centers-across,centers+across),axis=1)
        elevations = floor(xy.reshape(-1,2)).reshape(-1,2)
        valid = np.isfinite(elevations).all(axis=1)
        for i in np.flatnonzero(valid[:-1] & valid[1:]):
            # Preserve the road/gutter geometry and texture, even where the line
            # points toward the road. Only paint matched original pavement.
            ids = [(i,0),(i+1,0),(i+1,1),(i,1)]
            pts = [np.r_[xy[k,j],elevations[k,j]+.005] for k,j in ids]
            parts.quad(color,pts,[(station[k]/.65,j*width/.65) for k,j in ids])
            distances[color] += station[i+1]-station[i]
    return distances


def add_plaza(manifest, group, height):
    """Add M07 additions. 'height' samples the final terrain in world ENU."""
    from .house_kit import Parts
    _materials(manifest)
    parts = Parts()
    rng = np.random.default_rng(701)
    hedge = _hedge(parts,height,rng)
    trees = _trees(parts,height)
    fence = _fence(parts,height)
    _grates(parts,height)
    paint = _paint(parts,_yard_height())
    for _,v,f,uv,material,_ in parts.items("minoge_plaza",""):
        if not np.isfinite(v).all():
            raise ValueError(f"蓑毛広場の地面に当たらない頂点: {material}")
        manifest.add_mesh(group,"m07_plaza_"+material,v,f,uv,"m07_plaza_"+material,
                          cast_shadows=material not in {"white","ochre","slot","grate"})
    return {"hedge_length_m":hedge,"garden_trees":trees,"picket_length_m":fence,"grates":2,
            "paint_length_m":paint}
