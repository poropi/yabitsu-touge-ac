"""路面標示、沿道の壁・支柱、夏の草木を調査点に配置する。"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from . import config, dress_parts, forest_light, kn5, textures, town_objects
from .house_kit import Parts
from .kominoge_split import pieces
from .kominoge_surround import _local_tree
from .kominoge_t02b_greenery import blade_clumps, ground_texture, leaf_cluster, leaf_picture
from .kominoge_t02b_roadside import CIRCLE, DIAMOND, RECTANGLE, board, center_text, signs
from .start_lot import _merge
from .town import grid_drape

TRIANGLE_DOWN = np.array([[0.,1.],[.5,0.],[1.,1.]])
PENTAGON = np.array([[0.,0.],[1.,0.],[1.,.64],[.5,1.],[0.,.64]])
MARKING_LIFT = .019


def markings(layout, ground):
    r = layout
    lower, upper = r.feature_range("red_stripes")
    crossing, _ = r.coordinates(r.features["crosswalk_axis"])
    cross = float(crossing[0])
    white = "m02_white"
    road_height = lambda x,y: ground.road_z(np.c_[x,y])

    def strips(name, polygons, color, lift=MARKING_LIFT, cell=.45):
        poly = shapely.union_all(polygons).intersection(ground.asphalt.buffer(-.014))
        return pieces(f"LINES_m02_{name}",poly,road_height,lift,color,cell=cell,uv_scale=3.2)

    # The red strips are only in the downhill lane, including beyond the zebra.
    centers = [*np.arange(lower+.55, 91.0, 3.58), 99.3, 102.25]
    strips_red = [r.ribbon(s-.61, min(s+.61,upper), -3.01, -.24,step=.25)
                  for s in centers if s+.61 < cross-1.6 or s-.61 > cross+1.6]
    yield from strips("anti_skid",strips_red,"m02_red",.012)

    for name in ("concrete_bridge", "concrete_upper"):
        a, b = r.feature_range(name)
        region = r.ribbon(a,b,lambda s:-r.width(s,-1),lambda s:r.width(s,1))
        yield from strips(name,[region],"m02_concrete",.008,.52)
        # Parallel construction joints and transverse pour breaks.
        joints = [r.ribbon(a,b,-.012,.012)]
        joints += [r.ribbon(s-.012,s+.012,-3.39,3.39) for s in np.arange(a+4,b,5)]
        yield from strips(name+"_joints",joints,"m02_joint",.014,.7)

    # The seven stripes are long in the direction of traffic.
    zebra = [r.ribbon(cross-1.68,cross+1.68,x-.225,x+.225,step=.24)
             for x in np.arange(-2.76,2.8,.92)]
    yield from strips("crosswalk",zebra,white,.022)
    for name in ("stop_up", "stop_down"):
        s, o = r.coordinates(r.features[name])
        yield from strips(name,[r.ribbon(s[0]-.20,s[0]+.20,o[0]-1.49,o[0]+1.49)],white,.021)

    edges = [r.ribbon(-64.65,191.0,lambda s:side*(r.width(s,side)-.36),
                      lambda s:side*(r.width(s,side)-.215)) for side in [-1,1]]
    yield from strips("road_edges",edges,white,.019,.8)

    # The orange line at the approaches has staggered worn blocks alongside it.
    center = [r.ribbon(1.,78.4,-.075,.075),r.ribbon(cross+1.81,151.,-.075,.075)]
    yield from strips("center",center,"m02_orange",.021,.75)
    faded=[r.ribbon(a,min(a+1.45,190.),-.073,.073) for a in np.arange(151.,190.,1.82)]
    yield from strips("center_high",faded,"m02_orange_faded",.021,.75)
    segments = []
    for a,b in ((22.9,cross-1.9),(cross+1.9,118.)):
        for x in np.arange(a,b,.49):
            segments.extend((r.ribbon(x,min(b,x+.22),.083,.119),r.ribbon(x,min(b,x+.22),-.119,-.083)))
    yield from strips("center_worn",segments,"m02_orange_faded",.021,.7)

    for name in ("diamond_up_1", "diamond_up_2", "diamond_down_1", "diamond_down_2"):
        s, off = r.coordinates(r.features[name])
        s, off = s[0], off[0]
        hull = Polygon(r.at([s-2.08,s,s+2.08,s],[off,off+.55,off,off-.55]))
        inset = Polygon(r.at([s-1.32,s,s+1.32,s],[off,off+.34,off,off-.34]))
        yield from strips(name,[hull.difference(inset)],white,.023,.43)

    xy = r.features["num_40"][0]
    station, _ = r.coordinates(xy)
    p, n = r.road.frame(station+r.s0)
    right = n[0]                  # down-bound driver's right
    forward = np.array([-right[1],right[0]])
    for digit, x_off in (("4",-.36),("0",.36)):
        ctr = xy + x_off*right
        xy_corners = np.array([ctr+a*.66*right+b*3.85*forward for a,b in RECTANGLE-.5])
        footprint = orient(Polygon(xy_corners),sign=1)
        for k,(v,f,_) in enumerate(grid_drape(footprint,road_height,.025,cell=.42)):
            xy_rel = v[:,:2]-ctr
            uv = np.c_[.5+xy_rel@right/.66,.5+xy_rel@forward/3.85]
            yield f"LINES_m02_digit_{digit}_{k}",v,f,uv,f"m02_digit_{digit}",True


def retaining(layout, ground, contacts):
    for name, wall in layout.walls.items():
        s = layout.samples(wall.a,wall.b,step=.58)
        low_xy = layout.at(s,wall.side*wall.offset)
        crest_xy = layout.at(s,wall.side*(wall.offset+wall.batter(s)))
        under = ground.z(low_xy)
        toe = under - .012
        top = ground.road_z(layout.edges(s,wall.side))-.065+wall.height(s)
        top = np.maximum(top, under+.08)
        v = np.vstack([np.c_[low_xy,toe],np.c_[crest_xy,top]])
        ix = np.arange(len(s)-1)
        f = np.c_[ix,ix+1,ix+1+len(s),ix+len(s)]
        if wall.side < 0:
            f = f[:,::-1]
        uv = np.c_[np.tile((s-s[0])/3.2,2),np.r_[np.zeros(len(s)),(top-toe)/2.4]]
        yield f"1WALL_m02_{name}",v,f,uv,wall.material,True
        cap = Parts()
        for i in range(len(s)-1):
            p,q = v[len(s)+i:len(s)+i+2]
            step = (crest_xy[i]-low_xy[i])/wall.batter(s[i])*.21
            cap.quad("m02_capping",[p,q,q+[*step,0],p+[*step,0]],[[0,0],[.48,0],[.48,.21],[0,.21]])
        yield from cap.items(f"m02_coping_{name}","")
        contacts.extend(({"id":f"{name} toe {i}","position":p.tolist(),"base":float(z),"kind":"wall",
                          "sink_m":float(penetration)}
                         for i,(p,z,penetration) in enumerate(zip(low_xy[::5],toe[::5],(under-toe)[::5],strict=True))))

    terrace = orient(layout.terrace,sign=1)
    coords = np.array(terrace.exterior.coords)
    top = ground.terrace_height(coords)
    # Sample outside the platform at the foot. Its top remains aligned with the old statue.
    outward = coords - np.asarray(terrace.centroid.coords[0])
    points = coords + .08*outward/np.maximum(np.linalg.norm(outward,axis=1)[:,None],1e-3)
    z = ground.z(points)
    z = np.minimum(z,top-.08)-.02
    skirt = Parts()
    for i,(a,b) in enumerate(zip(coords[:-1],coords[1:],strict=True)):
        length = np.linalg.norm(a-b)
        skirt.quad("m02_rough",[[*a,z[i]],[*b,z[i+1]],[*b,top[i+1]],[*a,top[i]]],
                   [[0,0],[length/2.5,0],[length/2.5,(top[i+1]-z[i+1])/1.8],[0,(top[i]-z[i])/1.8]])
    yield from skirt.items("m02_statue_terrace","m02_rough")

    # The bridge rails and carriageway are the old placeholders. Only the
    # underside and edges are added here so the stream can be seen below them.
    bridge = Parts()
    a,b = layout.feature_range("bridge")
    for side in (-1,1):
        s = layout.samples(a+.25,b-.25,step=.66)
        edge = layout.at(s,side*(layout.width(s,side)+.47))
        top = ground.road_z(layout.edges(s,side))-.035
        for j in range(len(s)-1):
            p,q = edge[j:j+2]
            bridge.quad("m02_concrete",[[*q,top[j+1]-.56],[*p,top[j]-.56],[*p,top[j]],[*q,top[j+1]]],
                        [[0,0],[.45,0],[.45,.5],[0,.5]])
    for s in (a+.24,b-.24):
        pp = layout.at([s,s],[-4.18,4.18])
        road = ground.road_z(layout.at([s-.2,s+.2])).mean()
        p,q=pp
        bridge.quad("m02_concrete",[[*p,road-4.05],[*q,road-4.05],[*q,road-.45],[*p,road-.45]],
                        [[0,0],[2.5,0],[2.5,1.6],[0,1.6]])
    yield from bridge.items("m02_bridge","m02_concrete")
    yield from stream_stones(layout,ground)


def footing(ground, contacts, name, xy, radius, kind):
    theta = np.arange(12)*2*np.pi/12
    ring = xy + radius*np.c_[np.cos(theta),np.sin(theta)]
    values = ground.z(np.r_[xy[None,:],ring])
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: 足元の高さが取れません")
    low, high = float(values.min()), float(values.max())
    clearance = ground.asphalt.distance(Point(*xy)) - radius
    if clearance < .24:
        raise ValueError(f"{name}: 路端との距離 {clearance:.3f} m")
    base = high+.008
    contacts.append({"id":name,"position":xy.tolist(),"base":base,"ground_min":low,"ground_max":high,
                     "ground_clearance_m":.008,"road_clearance_m":clearance,"kind":kind})
    return base,low


def street_objects(layout, ground, contacts):
    fittings, poles, lights, cones, kerbs = Parts(), Parts(), Parts(), Parts(), Parts()
    wire_positions = {}
    for name, data in layout.spec["supports"].items():
        xy = layout.features[name][0]
        kind, bearing = data["kind"], data["bearing_deg"]
        radius = .17 if kind == "utility" else .10 if kind in ("info","rain_notice","light") else .065
        base,low = footing(ground,contacts,name,xy,radius,kind)
        color = "m02_pole" if kind == "utility" else "m02_rust" if kind == "info" else "m02_mirror_post" if kind == "mirror" else "m02_metal"
        pole = Parts()
        basis = np.array([np.sin(np.radians(bearing)),np.cos(np.radians(bearing))])
        roadward = layout.at(layout.coordinates(xy)[0])[0]-xy
        roadward /= np.linalg.norm(roadward)
        height = {"utility":9.5,"light":6.8,"info":5.64,"rain_notice":5.67,"mirror":2.33,"crossing":2.45,"stop":2.36,
                  "curves":2.36,"parking":1.56,"left":1.69}[kind]
        pole.cyl(color,[*xy,low-.12],[*xy,base+height],radius,seg=12)
        yield from pole.items(f"m02_post_{name}", color)
        if kind == "utility":
            wire_positions[name]=[*xy,base]
            cross = np.array([-roadward[1],roadward[0]])
            for h,length in ((9.42,1.38),(8.68,1.12),(7.52,.70)):
                fittings.cyl("m02_rust",np.r_[xy-cross*length/2,base+h],np.r_[xy+cross*length/2,base+h],.037)
                for pos in (-.39,.0,.39):
                    q=xy+cross*pos
                    fittings.cyl("m02_insulator",[*q,base+h],[*q,base+h+.14],.034)
            if name in {"elec_e4","elec_e6","elec_w4"}:
                q=xy+roadward*.24
                fittings.cyl("m02_pole",[*q,base+7.62],[*q,base+8.38],.23,seg=10)
            continue
        if kind == "light":
            arm = xy+roadward*.62
            lights.cyl("m02_metal",[*xy,base+height-.13],[*arm,base+height+.07],.035)
            lights.cyl("m02_rust",[*arm-roadward*.13,base+height+.07],[*arm+roadward*.22,base+height+.07],.075,seg=10)
            continue
        if kind in ("info","rain_notice"):
            is_electronic = kind == "info"
            reach, width, panel_h = (2.15,2.75,.70) if is_electronic else (1.87,1.85,.94)
            arm = xy + roadward*reach
            fittings.cyl(color,[*xy,base+height],[*arm,base+height],.057)
            board(fittings,arm,base+5.48,bearing,width,panel_h,RECTANGLE,kind,
                  depth=.19 if is_electronic else .046)
            continue
        shape,w,h,vertical = {
            "mirror":(CIRCLE,.64,.64,2.15),"crossing":(PENTAGON,.60,.60,2.36),
            "stop":(TRIANGLE_DOWN,.60,.60*math.sqrt(3)/2,2.22),
            "curves":(DIAMOND,.45*math.sqrt(2),.45*math.sqrt(2),2.14),
            "parking":(RECTANGLE,.31,.39,1.44),"left":(RECTANGLE,.45,.225,1.61),
        }[kind]
        board(fittings,xy+basis*.089,base+vertical,bearing,w,h,shape,kind,
              depth=.085 if kind == "mirror" else .026,bulge=.053 if kind == "mirror" else 0.)
    for name,v,f,uv,material,visible in fittings.items("m02_signs",""):
        yield name.replace("t02b_", "m02_"),v,f,uv,material.replace("t02b_","m02_"),visible
    yield from lights.items("m02_lights","")
    for side in ("e","w"):
        route = [p for k,p in sorted(wire_positions.items()) if k.startswith("elec_"+side)]
        for tier,top,sag,n in (("power",9.46,.61,3),("phone",7.76,.86,4)):
            yield f"m02_wires_{side}_{tier}",*dress_parts.wire_mesh(route,n_wires=n,top=top,sag=sag,width=.018,steps=18),"m02_wire",True
    across = [[wire_positions[x] for x in pair] for pair in
              (("elec_e1","elec_w1"),("elec_e4","elec_w3"),("elec_e6","elec_w4"),("elec_e7","elec_w5"))]
    for idx,pair in enumerate(across):
        yield f"m02_wires_cross_{idx}",*dress_parts.wire_mesh(pair,n_wires=2,top=8.9,sag=.44,width=.017,steps=12),"m02_wire",True

    for name in layout.spec["cones"]:
        xy=layout.features[name][0]
        if not ground.yard.covers(Point(*xy)):
            raise ValueError("三角コーンが折り返し場の外です")
        base,lo=footing(ground,contacts,name,xy,.19,"cone")
        yield f"m02_{name}",*town_objects._cone(xy,base-.006),"m02_cone",True
        p0 = [*xy,base+.19]
        p1 = [*xy,base+.28]
        cones.cyl("m02_cone_band",p0,p1,.085,seg=10)
    yield from cones.items("m02_cones","")
    for name in layout.spec["bollards"]:
        xy=layout.features[name][0]
        base,lo=footing(ground,contacts,name,xy,.056,"bollard")
        bollard=Parts()
        bollard.cyl("m02_bollard",[*xy,lo-.012],[*xy,base+.69],.052,seg=10)
        bollard.cyl("m02_bollard_band",[*xy,base+.47],[*xy,base+.59],.054,seg=10)
        yield from bollard.items(f"m02_{name}","m02_bollard")
    spur_paint=layout.ribbon(89.4,90.0,5.65,8.4).intersection(ground.yard)
    yield from pieces("LINES_m02_turnaround_paint",spur_paint,lambda x,y:ground.yard_z(np.c_[x,y]),
                      .012,"m02_white",cell=.55)


    for a,b in ((69.0,89.1),(96.7,102.6)):
        st=layout.samples(a,b,step=.70)
        for i,j in zip(st[:-1],st[1:],strict=True):
            xy=layout.at([i,j,i,j],[4.25,4.25,4.43,4.43])
            if not ground.yard.covers(Point(*xy.mean(0))):
                continue
            z = ground.yard_z(xy)+.046
            kerbs.quad("m02_capping",[[*xy[n],z[n]] for n in (0,1,3,2)],[[0,0],[.7,0],[.7,.18],[0,.18]])
            kerbs.quad("m02_capping",[[*xy[n],z[n]+dz] for n,dz in ((0,-.055),(1,-.055),(1,0),(0,0))],
                       [[0,0],[.7,0],[.7,.06],[0,.06]])
    yield from kerbs.items("m02_kerb","")
    yield from railings(layout,ground,contacts)
    yield from low_leaf_screens(layout,ground,contacts)


def railings(layout, ground, contacts):
    for i,(a,b,side,l,h) in enumerate([(-25,-18,-1,5.33,.88),(24.4,29.6,-1,5.07,.90),(30.6,34.,-1,5.12,.88),
                                       (-24.4,-13.5,1,4.5,.87),(152.5,166.4,1,4.78,.80),
                                       (196.5,215.7,1,4.76,.80)]):
        part=Parts()
        panel=i>=4
        xy=layout.at(layout.samples(a,b,step=1.8 if panel else .35),side*l)
        z=ground.z(xy)
        for j in range(len(xy)-1):
            if panel:
                p,q=xy[j:j+2]
                size=np.linalg.norm(q-p)
                part.quad("m02_wiremesh",[[*p,z[j]+.16],[*q,z[j+1]+.16],[*q,z[j+1]+h],[*p,z[j]+h]],
                          [[0,0],[size*6,0],[size*6,(h-.16)*6],[0,(h-.16)*6]])
            for dz in (.17,h):
                part.cyl("m02_rail",[*xy[j],z[j]+dz],[*xy[j+1],z[j+1]+dz],.022,seg=6)
        for p,base in zip(xy,z,strict=True):
            part.cyl("m02_rail",[*p,base-.012],[*p,base+h],.014,seg=6)
            contacts.append({"id":f"rail_{i}","kind":"rail","position":p.tolist(),"base":float(base-.012)})
        yield from part.items(f"m02_rail_{i}","m02_rail")


def vegetation(layout, ground, contacts):
    rng = np.random.default_rng(146902)
    models, _ = forest_light.load_assets(forest_light.CATALOG)
    blocked = ground.pavement.buffer(.45).union(ground.yard.buffer(.70)).union(layout.protected.buffer(.25))
    blocked = blocked.union(layout.terrace.buffer(.35)).union(ground.channel.buffer(1.95))
    for key, polygon in layout.plants.items():
        area = polygon.difference(blocked)
        if area.is_empty:
            continue
        wood = area.difference(ground.pavement.buffer(1.75))
        lo_x,lo_y,hi_x,hi_y=area.bounds
        xx, yy = np.meshgrid(np.arange(lo_x+.38,hi_x,3.35),np.arange(lo_y+.38,hi_y,3.35))
        sites = np.c_[xx.ravel(),yy.ravel()]
        sites += rng.uniform(-.74,.74,sites.shape)
        sites = sites[shapely.contains_xy(wood,*sites.T)]
        if "hedge" in key:
            sites=sites[::4]
        for i,(p,z) in enumerate(zip(sites,ground.z(sites),strict=True)):
            if not np.isfinite(z):
                continue
            if min(np.linalg.norm(p-q) for q in layout.features["info_arm"]) < 3.0:
                continue
            h=rng.uniform(4.3,8.7) if key in {"east_turn","west_bridge","west_houses_hedge"} else rng.uniform(5.9,11.5)
            model=models[("near_broadleaf_a","near_broadleaf_b")[i%2]]
            name,v,f,uv,_,_ = _local_tree(f"m02_tree_{key}_{i:02}",model,*p,z-.015,h,rng.uniform(0,2*np.pi))
            # Keep all new geometry inside the change boundary.
            keep=shapely.covers(layout.scope,shapely.points(v[:,:2]))[f].all(1)
            if not keep.all():
                continue
            yield name,v,f,uv,"m02_tree",True
            contacts.append({"id":name,"kind":"tree","position":p.tolist(),"base":float(z-.015)})

        step=.72 if "green" in key or "bridge" in key or "hedge" in key else .93
        xx, yy = np.meshgrid(np.arange(lo_x+.25,hi_x,step),np.arange(lo_y+.25,hi_y,step))
        points = np.c_[xx.ravel(),yy.ravel()]
        points += rng.uniform(-.27,.27,points.shape)
        sites = points[shapely.contains_xy(area,*points.T)]
        heights = ground.z(sites)
        valid = np.isfinite(heights)
        sites,heights=sites[valid],heights[valid]
        if not len(sites):
            continue
        grass_sites = sites[::2]
        blades = rng.uniform(.23,.67,len(grass_sites))
        yield from blade_clumps(grass_sites,blades,lambda x,y:ground.z(np.c_[x,y])-.018,rng,"m02_grass",
                                f"m02_grass_{key}",wide=True,stems=6)
        greenery=Parts()
        for idx,(p,z) in enumerate(zip(sites[::2],heights[::2],strict=True)):
            lift = rng.uniform(.36,1.05)
            if ("green" in key or "bridge" in key) and idx%3 != 0:
                lift *= rng.uniform(1.08,1.55)
            spread=rng.uniform(.32,.59)
            if not layout.scope.covers(Point(*p).buffer(spread+.45)):
                continue
            for q,_,uv in leaf_cluster([*p,z+lift*.60],[spread,spread,lift*.98],rng,4):
                greenery.quad("m02_leaf",q,uv)
            contacts.append({"id":f"shrubs_{key}","kind":"grass","position":p.tolist(),"base":float(z-.018)})
        yield from greenery.items(f"m02_shrub_{key}","")


def granular(color, *, seed, scale=21):
    rng=np.random.default_rng(seed)
    low=textures.periodic_noise(512,scale,rng)-.5
    high=textures.periodic_noise(512,6,rng)-.5
    out=np.asarray(color)+(low*33+high*40+rng.normal(0,5.,(512,512)))[...,None]
    return Image.fromarray(np.uint8(np.clip(out,0,255)))


def sign_images():
    images=dict(signs())
    yield from ((name,images[name]) for name in ("left","curves","mirror"))
    for name in ("crossing","stop","parking","info"):
        shape = {"crossing":PENTAGON,"stop":TRIANGLE_DOWN,"parking":RECTANGLE,"info":RECTANGLE}[name]
        color = {"crossing":"#2d68a1","stop":"#c8332a","parking":"#225c87","info":"#292c2c"}[name]
        im=Image.new("RGB",(384,384),color)
        draw=ImageDraw.Draw(im)
        draw.polygon([tuple(v) for v in shape*[354,-354]+[15,369]],outline="#e4e6de" if name!="info" else "#73736e",width=11)
        if name == "crossing":
            draw.ellipse((176,102,207,133),fill="#edeee6")
            draw.line([(186,142),(167,194),(180,225),(155,263)],fill="#edeee6",width=16)
            draw.line([(174,167),(210,168),(234,190)],fill="#edeee6",width=12)
            draw.line([(174,200),(203,227),(214,257)],fill="#edeee6",width=16)
            for x in range(67,293,54):
                draw.polygon([(x,292),(x+31,292),(x+50,270),(x+24,270)],fill="#edeee6")
        elif name == "stop":
            center_text(draw,(192,99),"止まれ",72,"#f4f1e8")
        elif name == "parking":
            center_text(draw,(192,166),"P",193,"#f5f1e8","arial_bold")
        yield name,im
    rain=Image.new("RGB",(600,318),"#e5e5db")
    draw=ImageDraw.Draw(rain)
    center_text(draw,(300,36),"通　行　規　制",48,"#af382e")
    for i,line in enumerate(("この道路は連続雨量100mm","時間雨量20mmで、これより",
                             "宮ヶ瀬地内まで、通行止と","なります。")):
        draw.text((25,74+i*53),line,fill="#304b78",
                  font=ImageFont.truetype(config.font_file("gothic_bold"),43))
    center_text(draw,(480,283),"神 奈 川 県",28,"#304b78")
    yield "rain_notice",rain


def digit_image(digit):
    image=Image.new("RGBA",(192,512))
    draw=ImageDraw.Draw(image)
    col=(174,109,49,255)
    if digit=="0":
        draw.polygon([(12,0),(178,0),(191,33),(191,480),(178,511),(12,511),(0,480),(0,33)], fill=col)
        draw.rectangle((50,85,142,427),fill=(0,0,0,0))
    else:
        draw.polygon([(112,0),(168,0),(168,302),(190,302),(190,382),(168,382),(168,511),(115,511),
                      (115,382),(0,382),(0,294)],fill=col)
        draw.polygon([(43,307),(115,307),(115,109)],fill=(0,0,0,0))
    rng=np.random.default_rng(175)
    px=np.asarray(image).copy()
    faded=rng.random(px.shape[:2])<.012
    px[faded,3]=0
    return Image.fromarray(px)


def materials(manifest, formal):
    def write(name, image, **kwargs):
        path=f"m02_{name}.dds"
        (manifest.root/path).write_bytes(kn5.dds_bytes(image,alpha_ref=kwargs.get("alpha_ref")))
        manifest.add_material("m02_"+name,texture=path,**kwargs)

    for i,(key,color) in enumerate({
        "red":(105,60,55),"concrete":(131,128,119),"yard":(95,94,89),"white":(213,215,204),
        "orange":(181,113,57),"orange_faded":(147,99,63),"joint":(98,95,87),"terrace":(87,95,62),
        "capping":(131,131,119),"pole":(111,114,106),"rail":(182,193,188),
    }.items()):
        write(key,granular(color,seed=862+i))
    write("ground",ground_texture("forest"))
    write("gravel",ground_texture("gravel"))
    write("bed",granular((107,104,92),seed=1298,scale=49))
    write("water",water_texture())
    chain=Image.new("RGBA",(96,96))
    draw=ImageDraw.Draw(chain)
    for offset in (-96,0,96,192):
        draw.line([(0,offset),(96,offset+96)],fill=(125,160,154,255),width=4)
        draw.line([(0,offset),(96,offset-96)],fill=(125,160,154,255),width=4)
    write("wiremesh",chain,alpha=True,alpha_ref=.23,two_sided=True)
    for name,filename in (("kenchi","dress_mt_wall_block_aged"),("rough","dress_mt_wall_nozura")):
        tex=f"m02_{name}.dds"
        normal=f"m02_{name}_nm.dds"
        (manifest.root/tex).write_bytes((formal/f"extension/{filename}.dds").read_bytes())
        (manifest.root/normal).write_bytes((formal/f"extension/{filename}_nm.dds").read_bytes())
        manifest.add_material("m02_"+name,texture=tex,normal_texture=normal,two_sided=True)
    leafs=leaf_picture()
    leaves=np.asarray(leafs).copy()
    leaves[...,:3]=np.uint8(np.clip(leaves[...,:3]*[.87,.93,1.11],0,255))
    leafs=Image.fromarray(leaves)
    write("leaf",leafs,alpha=True,alpha_ref=.26,two_sided=True)
    _, atlases=forest_light.load_assets(forest_light.CATALOG)
    tree="m02_tree.dds"
    with Image.open(atlases["middle"]) as original:
        atlas=np.asarray(original.convert("RGBA")).copy()
    atlas[...,:3]=np.uint8(np.clip(atlas[...,:3]*[1.17,1.20,1.13],0,255))
    (manifest.root/tree).write_bytes(kn5.dds_bytes(Image.fromarray(atlas),alpha_ref=.30))
    manifest.add_material("m02_tree",texture=tree,alpha=True,alpha_ref=.30)
    for name,color in {"grass":(.25,.36,.12),"metal":(.56,.58,.56),"wire":(.15,.14,.13),"rust":(.28,.26,.24),
                       "mirror_post":(.66,.32,.13),"cone":(.73,.22,.10),"cone_band":(.82,.82,.75),
                       "insulator":(.69,.68,.61),"bollard":(.16,.26,.22),"bollard_band":(.73,.55,.14)}.items():
        manifest.add_material("m02_"+name,color=color,two_sided=name in {"grass","wire"})
    manifest.add_material("m02_sign_metal",color=(.55,.56,.54))
    for name,im in sign_images():
        path=f"m02_sign_{name}.dds"
        (manifest.root/path).write_bytes(kn5.dds_bytes(im))
        manifest.add_material(f"m02_sign_{name}",texture=path)
    for digit in ("4","0"):
        write("digit_"+digit,digit_image(digit),alpha=True,alpha_ref=.24)


def low_leaf_screens(layout, ground, contacts):
    rng=np.random.default_rng(833801)
    patches=[
        ("hill_vines",37.4,55.6,-4.76,1.45,2.5),
        ("m110_brush",-24.3,-15.9,-5.74,1.02,1.95),
        ("forecourt_hedge",75.3,89.,-5.14,1.05,2.30),
        ("bridge_ivy",118.8,139.3,-4.92,1.25,2.75),
        ("upper_east",151.7,185.,-5.32,.87,1.85),
        ("upper_west",154.3,210.4,5.86,.92,1.85),
        ("short_west_hedge",15.5,48.8,5.20,.79,1.45),
    ]
    avoid=layout.protected.buffer(.25).union(layout.terrace.buffer(.3))
    supports=np.concatenate([layout.features[k] for k in layout.spec["supports"]])
    for tag,a,b,o,spread,height in patches:
        parts=Parts()
        sta=layout.samples(a,b,step=.80)
        xy=layout.at(sta,o+rng.uniform(.02,.39,len(sta))*np.sign(o))
        for j,(p,z) in enumerate(zip(xy,ground.z(xy),strict=True)):
            if (not np.isfinite(z) or avoid.contains(Point(*p))
                    or ground.pavement.distance(Point(*p))<.36
                    or np.linalg.norm(supports-p,axis=1).min()<.75):
                continue
            h=rng.uniform(height*.53,height)
            sc=rng.uniform(.72,.95)*spread
            for k in range(2):
                d = h*.67 if k==0 else h*.31
                for v,_,uv in leaf_cluster([*p,z+d],[sc,sc,h*.57],rng,7):
                    parts.quad("m02_leaf",v,uv)
            contacts.append({"id":f"{tag}_{j}","kind":"grass","position":p.tolist(),"base":float(z-.016)})
        yield from parts.items(f"m02_green_wall_{tag}","")

    # Keep the existing land elevations on the gravel side of the upper parking entrance.
    terrace=Polygon(layout.features["parking_gravel"]).difference(ground.pavement.buffer(.02)).difference(avoid)
    yield from pieces("m02_parking_gravel",terrace,lambda x,y:ground.z(np.c_[x,y]),.025,"m02_gravel",cell=.52)


def stream_stones(layout,ground):
    rng=np.random.default_rng(2147)
    parts=Parts()
    points=[]
    for s in np.arange(4.7,ground.channel.length-5,1.1):
        p=np.array(ground.channel.interpolate(s).coords[0])
        q=np.array(ground.channel.interpolate(s+.3).coords[0])
        d=q-p
        side=np.array([-d[1],d[0]])/np.linalg.norm(d)
        for offset in rng.uniform(-2.05,2.05,3):
            points.append(p+side*offset)
    points=np.asarray(points)
    ground_levels=ground.finished(points)
    for p,z in zip(points,ground_levels,strict=True):
        if not np.isfinite(z):
            continue
        radius=rng.uniform(.14,.46)
        height=radius*rng.uniform(.48,1.0)
        theta=np.arange(6)*2*np.pi/6+rng.uniform(0,np.pi)
        axes=radius*rng.uniform(.72,1.24,6)
        ring=p+axes[:,None]*np.c_[np.cos(theta),np.sin(theta)]
        top=p+(ring-p)*.61
        for i,j in enumerate(np.roll(np.arange(6),-1)):
            parts.quad("m02_bed",[[*ring[i],z-.036],[*ring[j],z-.036],[*top[j],z+height*.62],
                                [*top[i],z+height*.62]],[[0,0],[.28,0],[.28,.29],[0,.29]])
            parts.tri("m02_bed",[[*top[i],z+height*.62],[*top[j],z+height*.62],[*p,z+height]],
                      [[0,0],[.22,0],[.13,.17]])
    yield from parts.items("m02_streamstones","")


def water_texture():
    rng=np.random.default_rng(2304)
    low=textures.periodic_noise(512,38,rng)-.5
    foam=np.clip((textures.periodic_noise(512,12,rng)-.67)*2.2,0,1)
    y,x=np.mgrid[:512,:512]
    flow=np.maximum(0.,np.sin((x*.13)+(y*.047)+low*7))**8
    tone=(36*low+88*foam+54*flow)[...,None]+[59,80,75]
    return Image.fromarray(np.uint8(np.clip(tone,0,255)))
