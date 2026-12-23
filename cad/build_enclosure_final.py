"""Universal True Saucer — standalone FreeCAD 1.1 / Python 3.11 generator.

Assembly Z points toward the speaker. All geometry is nominal, in mm.
Run build_all(output_directory) inside FreeCAD to audit and export the four
production parts. The verified v4 geometry is embedded; no legacy files are used.
"""
from __future__ import annotations

from itertools import combinations, pairwise
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import FreeCAD as App
import Mesh
import MeshPart
import Part

V = App.Vector
DOC_NAME = "JabraPiEnclosure_Final"
EPS = 0.01
Z_BACK_END, Z_DECK_BOT, Z_DECK_TOP, Z_RIM, Z_FRONT = 5., 21., 23., 54., 62.
R_REAR_OUT, R_DECK, R_WAIST, R_FACE = 53., 59., 66.2, 59.
WALL, FLANGE_IN, FLANGE_H = 2.6, 47., 2.4
GRILLE_R, Z_SEAT, AIR_GAP = 40.5, 56., 2.2
Z_BEZEL = Z_SEAT + AIR_GAP
CUP_BOLT_R, REAR_BOLT_R = 52.5, 44.5
# Upper nut runways are midway between adjacent vents and outboard of the Pi bosses.
CUP_ANGLES, REAR_ANGLES = (67.5, 112.5, 225, 315), (22.5, 157.5, 202.5, 337.5)
NUT_H, NUT_AF, POCKET_H, POCKET_AF = 3., 4., 3.6, 4.45  # +0.05 mm looser than fireplace 4.40 mm print; 0.17 mm anti-spin margin
SCREW_R, SCREW_L, HEAD_R, HEAD_H = 1., 8., 1.75, 1.4
WASHER_R, WASHER_H, CB_R, CB_DEPTH = 2.5, 1., 3.1, 2.8
DRIVER_R, DRIVER_L = 3., 65.8
CUP_WASHER_SEAT, CUP_NUT_FACE, CUP_BLIND = 25., 21., 16.2
PI_Y0, PI_Y1, PCB_T, BOSS_H = 3., 33., 1.6, 3.8
PI_TOP, PI_BOTTOM = Z_DECK_BOT - BOSS_H, Z_DECK_BOT - BOSS_H - PCB_T
PI_HOLES = tuple((x, y) for x in (-29., 29.) for y in (6.5, 29.5))
USB_X, USB_Y, USB_W, USB_D = -15.5, -26., 39., 18.5  # long axis along X
PILOT_H, PILOT_GAP = .6, .30
CUP_PILOTS = ()  # flat full-perimeter bed contact on SaucerCup; 4x M2 bolts locate within +/-0.25 mm
CORD_ANGLE = 213.
POWER_X, POWER_Z, POWER_R = 8., 9., 2.4
POWER_ROUTE = ((-3., -9., 14.2), (0., -14., 17.4), (POWER_X, -19., 17.4),
               (POWER_X, -36.8, 17.4), (POWER_X, -46., POWER_Z), (POWER_X, -48., POWER_Z))
OTG_BEND_R, OTG_LEAD_R, OTG_Z = 12., 1.7, 9.3
USB_BOOT_ORIGIN, USB_SOCKET_ORIGIN = (-33., -34., 5.4), (2., -34., 5.4)
LOCK_ANGLES, LOCK_DEG, LOCK_CLEAR = (0, 120, 240), 15., .42
DWELL_DEG, LOCK_DROP, DETENT_H = 3.5, .30, .35
TAB_IN, TAB_OUT, TAB_HALF, TAB_TIP, TAB_BOTTOM = 60.8, 63.2, 5.5, 17.35, 40.4
TAB_WEB_Z = TAB_BOTTOM+.55
COLLAR_Z, COLLAR_R = TAB_BOTTOM, 66.1
RAIL_IN = 60.8
RAIL_FULL_Z = COLLAR_Z + COLLAR_R - WALL - RAIL_IN  # 45-degree radial lead-in
LOCK_TRAVEL = math.radians(LOCK_DEG) * R_WAIST  # arc coordinate at R_WAIST
DWELL_ARC = math.radians(DWELL_DEG)*R_WAIST
ENTRY_END = LOCK_TRAVEL + TAB_HALF + LOCK_CLEAR
TRACK_END = LOCK_TRAVEL + TAB_TIP + LOCK_CLEAR
TRACK_FLOOR = TAB_BOTTOM - LOCK_CLEAR
JABRA_PROFILE = ((0., 3., 46., 46.), (3., 6., 40., 40.),
                 (9., 13., 45., 58.), (22., 8.5, 58., 60.), (30.5, 2.5, 60., 58.2))


def polar(r, a):
    a = math.radians(a)
    return r * math.cos(a), r * math.sin(a)


def rear_radius(z):
    return R_REAR_OUT + (R_DECK - R_REAR_OUT) * (z - Z_BACK_END) / (Z_DECK_TOP - Z_BACK_END)


def cup_radius(z):
    if z <= COLLAR_Z:
        return R_DECK + (COLLAR_R-R_DECK)*(z-Z_DECK_TOP)/(COLLAR_Z-Z_DECK_TOP)
    return COLLAR_R + (R_WAIST-COLLAR_R)*(z-COLLAR_Z)/(Z_RIM-COLLAR_Z)


def rail_inner_radius(z):
    return max(RAIL_IN, COLLAR_R-WALL-(z-COLLAR_Z))


def cyl(r, h, x=0., y=0., z=0., axis=None):
    return Part.makeCylinder(r, h, V(x, y, z), V(0, 0, 1) if axis is None else axis)


def cone(r0, r1, h, x=0., y=0., z=0.):
    if r0 == r1:
        return cyl(r0, h, x, y, z)
    return Part.makeCone(r0, r1, h, V(x, y, z))


def box(x, y, z, w, d, h):
    return Part.makeBox(w, d, h, V(x, y, z))


def wire(points):
    return Part.makePolygon([V(*p) for p in (*points, points[0])])


def prism(points, direction):
    return Part.Face(wire(points)).extrude(V(*direction))


def revolve(section):
    return Part.Face(wire([(r, 0, z) for r, z in section])).revolve(V(), V(0, 0, 1), 360)


def fuse(first, *rest):
    return (first.multiFuse(list(rest)) if rest else first).removeSplitter()


def moved(shape, x=0., y=0., z=0.):
    shape = shape.copy()
    shape.translate(V(x, y, z))
    return shape


def rotated(shape, a):
    shape = shape.copy()
    shape.rotate(V(), V(0, 0, 1), a)
    return shape


def rounded_wire(cx, cy, z, w, d, r):
    x, y = w / 2 - r, d / 2 - r
    edges = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        center = V(cx + sx*x, cy + sy*y, z)
        a = i * math.pi / 2
        p, m, q = [center + V(r*math.cos(t), r*math.sin(t), 0)
                   for t in (a, a + math.pi/4, a + math.pi/2)]
        if edges:
            edges.append(Part.makeLine(end, p))
        else:
            start = p
        edges.append(Part.Arc(p, m, q).toShape())
        end = q
    return Part.Wire([*edges, Part.makeLine(end, start)])


def oval(cx, cy, z, w, d, r, h):
    return Part.Face(rounded_wire(cx, cy, z, w, d, r)).extrude(V(0, 0, h))


def hex_wire(x, y, z, af):
    return wire([(x + u, y + v, z) for u, v in
                 (polar(af / math.sqrt(3), 60*i) for i in range(6))])


def hex_solid(x, y, z, af, h):
    return Part.Face(hex_wire(x, y, z, af)).extrude(V(0, 0, h))


def gothic(x, y, floor, spring, width, depth):
    h = width / 2
    return prism([(x-h, y, floor), (x+h, y, floor), (x+h, y, spring),
                  (x, y, spring+h), (x-h, y, spring)], (0, depth, 0))


def steps(x, y, z, direction, width, r, tangential=False):
    a, b = (2*r, width) if tangential else (width, 2*r)
    slot_z, square_z = (z, z+.2) if direction > 0 else (z-.2, z-.4)
    return (box(x-a/2, y-b/2, slot_z, a, b, .2),
            box(x-r, y-r, square_z, 2*r, 2*r, .2))


def rear_counterbore(x, y):
    return fuse(cyl(CB_R, CB_DEPTH+EPS, x, y, -EPS),
                cyl(1.25, Z_BACK_END+2*EPS, x, y, -EPS),
                *steps(x, y, CB_DEPTH, 1, 2*CB_R, 1.25))


def side_pocket(r, mouth, z, bore_lo, bore_hi, af=POCKET_AF):
    c, a = af / math.sqrt(3), af/2
    x = mouth-EPS
    chute = prism([(x, -a, z), (r+c/2, -a, z), (r+c, 0, z),
                   (r+c/2, a, z), (x, a, z)], (0, 0, POCKET_H))

    def end(radial, flare):
        return wire([(radial, -a-flare, z-flare), (radial, a+flare, z-flare),
                     (radial, a+flare, z+POCKET_H+flare),
                     (radial, -a-flare, z+POCKET_H+flare)])

    lead = Part.makeLoft([end(x, .4), end(mouth+.4, 0)], True, True)
    return fuse(chute, lead, cyl(1.25, bore_hi-bore_lo, r, 0, bore_lo),
                *steps(r, 0, z, -1, af, 1.25, True))


def pi_boss(x, y):
    # Keep the production boss diameters and the hex-corner wall after
    # increasing the height: the original taper reaches the pocket shoulder.
    shoulder = Z_DECK_TOP-POCKET_H
    return fuse(cone(3.4, 4.83, shoulder-PI_TOP, x, y, PI_TOP),
                cone(4.83, 5.2, Z_DECK_BOT-shoulder, x, y, shoulder))


def pi_pocket(x, y, af=POCKET_AF):
    z = Z_DECK_TOP - POCKET_H
    lead = Part.makeLoft([hex_wire(x, y, Z_DECK_TOP-.4, af),
                         hex_wire(x, y, Z_DECK_TOP+EPS, af+.8+2*EPS)], True, True)
    return fuse(hex_solid(x, y, z, af, POCKET_H+EPS), lead,
                cyl(1.2, Z_DECK_TOP-PI_TOP+2*EPS, x, y, PI_TOP-EPS),
                *steps(x, y, z, -1, af, 1.2, True))


def sector(a, b, z, height):
    """Open wedge covering the part; sectors here never exceed 60 degrees."""
    return prism([(0, 0, z), (*polar(110, a), z), (*polar(110, b), z)], (0, 0, height))


def arc_angle(u):
    return math.degrees(u / R_WAIST)


def arc_ramp(u0, u1, z_floor, roof, corners=()):
    """Ruled 1:1 ramp sampled in radial planes; oversize radial tool."""
    n = math.ceil(u1-u0)
    profiles = []
    stations = set(u0+(u1-u0)*i/n for i in range(n+1))
    stations.update(u for u in corners if u0 < u < u1)
    for u in sorted(stations):
        xy0, xy1 = polar(55, arc_angle(u)), polar(68, arc_angle(u))
        profiles.append(wire([(*xy0, z_floor), (*xy1, z_floor),
                              (*xy1, roof(u)), (*xy0, roof(u))]))
    return Part.makeLoft(profiles, True, True)


def toe_roof(u):
    return Z_RIM-(min(u, TAB_TIP-DWELL_ARC)-TAB_HALF)


def track_roof(u):
    return toe_roof(u-LOCK_TRAVEL)+LOCK_CLEAR+LOCK_DROP


def tab():
    band = revolve([(TAB_IN, TAB_WEB_Z), (TAB_OUT, TAB_WEB_Z),
                    (TAB_OUT, Z_RIM+.9), (TAB_IN, Z_RIM+.9)])
    stem = band.common(sector(arc_angle(-TAB_HALF), arc_angle(TAB_HALF), TAB_WEB_Z, 15))
    toe = band.common(arc_ramp(TAB_HALF, TAB_TIP, TAB_WEB_Z, toe_roof,
                               (TAB_TIP-DWELL_ARC,)))
    nib = revolve([(62.7, TAB_BOTTOM), (TAB_OUT, TAB_BOTTOM),
                   (TAB_OUT, TAB_WEB_Z+.1), (62.7, TAB_WEB_Z+.1)]).common(
        sector(arc_angle(TAB_TIP-.9), arc_angle(TAB_TIP), TAB_BOTTOM, 1))
    # 45-degree flare entirely above the mating plane, outside the track.
    root = band.common(prism([(59, -5., Z_RIM), (59, 5., Z_RIM),
                             (59, 5.9, Z_RIM+.9), (59, -5.9, Z_RIM+.9)], (6, 0, 0)))
    return fuse(stem, toe, nib, root)


def detent():
    high = TAB_BOTTOM+.17
    low = high-DETENT_H
    radial = prism([(63.7, -.75, low-1.), (64.3, -.75, low-1.),
                    (64.3, -.75, high), (62.65, -.75, high)], (0, 1.5, 0))
    ramp = prism([(62.5, -.75, low-1.), (62.5, .75, low-1.),
                  (62.5, .75, low), (62.5, .4, high),
                  (62.5, -.4, high), (62.5, -.75, low)], (2, 0, 0))
    return rotated(radial.common(ramp), arc_angle(LOCK_TRAVEL+TAB_TIP-DWELL_ARC))


def bayonet_rails():
    # Cut the internal rail separately: neither tool ever cuts the outer skin.
    # Radial underside ramps at 45 degrees; the twist channel closes at 1:1
    # from its positive-stop end in the cup's bottom-down print orientation.
    rail = revolve([(COLLAR_R-WALL, COLLAR_Z), (R_WAIST-2.0, COLLAR_Z),
                    (R_WAIST-2.0, Z_RIM), (RAIL_IN, Z_RIM), (RAIL_IN, RAIL_FULL_Z)])
    entry = sector(arc_angle(-TAB_HALF-LOCK_CLEAR), arc_angle(ENTRY_END),
                   TRACK_FLOOR, Z_RIM-TRACK_FLOOR+EPS)
    track = arc_ramp(ENTRY_END, TRACK_END, TRACK_FLOOR, track_roof,
                     (LOCK_TRAVEL+TAB_TIP-DWELL_ARC,))
    for a in LOCK_ANGLES:
        rail = rail.cut(rotated(entry, a)).cut(rotated(track, a))
    return rail


def build_bezel():
    # 0.4 mm axial shadow break at seam. The body overhang is <= 42°.
    bezel = revolve([(R_WAIST-.4, Z_RIM), (R_WAIST-.36, Z_RIM+.4),
                     (R_FACE, Z_FRONT), (GRILLE_R+1.8, Z_FRONT),
                     (GRILLE_R, Z_FRONT-1.8), (GRILLE_R, Z_BEZEL),
                     (57.8, Z_BEZEL), (57.8, Z_SEAT), (59.1, Z_SEAT),
                     (60.95, Z_RIM)])
    tongue = tab()
    return fuse(bezel, *(rotated(tongue, a) for a in LOCK_ANGLES))


def cord_notch(z, h):
    # Runs through the deck and cup flange; there is no 3 mm-deep blind
    # groove trying to fit a 3.5 mm cable beneath a loaded rubber foot.
    return rotated(box(40., -3., z, 11., 6., h), CORD_ANGLE)


def build_cup():
    cup = revolve([(FLANGE_IN, Z_DECK_TOP), (R_DECK, Z_DECK_TOP),
                   (COLLAR_R, COLLAR_Z),
                   (R_WAIST, Z_RIM), (R_WAIST-WALL, Z_RIM),
                   (COLLAR_R-WALL, COLLAR_Z),
                   (cup_radius(Z_DECK_TOP+FLANGE_H)-WALL, Z_DECK_TOP+FLANGE_H),
                   (FLANGE_IN, Z_DECK_TOP+FLANGE_H)])
    # The ledges also locate the speaker; a separate rib is unnecessary.
    pilots = [revolve([(lo, Z_DECK_TOP-PILOT_H), (hi, Z_DECK_TOP-PILOT_H),
                       (hi, Z_DECK_TOP), (lo, Z_DECK_TOP)]) for lo, hi in CUP_PILOTS]
    cup = fuse(cup, bayonet_rails(), *(rotated(detent(), a) for a in LOCK_ANGLES), *pilots)
    cup = cup.cut(cord_notch(Z_DECK_TOP-PILOT_H-EPS, FLANGE_H+PILOT_H+2*EPS))
    for a in CUP_ANGLES:
        x, y = polar(CUP_BOLT_R, a)
        cup = cup.cut(cyl(1.25, FLANGE_H+2*EPS, x, y, Z_DECK_TOP-EPS))
        cup = cup.cut(cyl(2.9, Z_DECK_TOP+FLANGE_H-CUP_WASHER_SEAT+EPS, x, y, CUP_WASHER_SEAT))
    return cup.removeSplitter()


def lug(a, inner, z0, shoulder, top):
    # Rear lugs flare into the deck from an inverted 45° gusset; the cup
    # lugs start on the deck itself and taper below the blind bore.
    root = lambda z: rear_radius(z)-WALL+.65
    y = -5.
    return rotated(prism([(inner, y, z0), (root(z0), y, z0),
                          (root(top), y, top), (inner+top-shoulder, y, top),
                          (inner, y, shoulder)], (0, 10., 0)), a)


def power_saddle():
    x, y, z = POWER_X-7.8, -46., Z_BACK_END
    root = prism([(x, -55, z), (x, y, z),
                  (x, y+Z_DECK_BOT-z, Z_DECK_BOT), (x, -55, Z_DECK_BOT)], (15.6, 0, 0))
    groove = fuse(box(POWER_X-2.8, -56, z-EPS, 5.6, 39, POWER_Z-z+EPS),
                  cyl(2.8, 39, POWER_X, -56, POWER_Z, V(0, 1, 0)))
    chase = cable(POWER_ROUTE, 2.8)
    return root.cut(groove).cut(chase).common(
        cone(R_REAR_OUT, rear_radius(Z_DECK_BOT), Z_DECK_BOT-z, z=z))


def build_chassis():
    shell = revolve([(R_REAR_OUT, Z_BACK_END), (R_DECK, Z_DECK_TOP), (0, Z_DECK_TOP),
                     (0, Z_DECK_BOT), (rear_radius(Z_DECK_BOT)-WALL, Z_DECK_BOT),
                     (R_REAR_OUT-WALL, Z_BACK_END)])
    backs = [lug(a, 39., Z_BACK_END, 14., Z_DECK_BOT) for a in REAR_ANGLES]
    # Cup lug crown merges directly into the deck over the pocket.
    cups = [rotated(prism([(49.2, -5, 14.), (rear_radius(14.)-WALL+.65, -5, 14.),
                           (rear_radius(Z_DECK_BOT)-WALL+.65, -5, Z_DECK_BOT),
                           (47.2, -5, Z_DECK_BOT), (47.2, -5, 16.)], (0, 10, 0)), a)
            for a in CUP_ANGLES]
    backing = [revolve([(lo-PILOT_GAP, Z_DECK_BOT-PILOT_H),
                        (hi+PILOT_GAP, Z_DECK_BOT-PILOT_H),
                        (hi+PILOT_GAP, Z_DECK_BOT), (lo-PILOT_GAP, Z_DECK_BOT)])
               for lo, hi in CUP_PILOTS]
    body = fuse(shell, power_saddle(), *backs, *cups, *backing, *(pi_boss(x, y) for x, y in PI_HOLES))
    for lo, hi in CUP_PILOTS:
        body = body.cut(revolve([(lo-PILOT_GAP, Z_DECK_TOP-PILOT_H),
                                 (hi+PILOT_GAP, Z_DECK_TOP-PILOT_H),
                                 (hi+PILOT_GAP, Z_DECK_TOP+EPS),
                                 (lo-PILOT_GAP, Z_DECK_TOP+EPS)]))
    body = body.cut(oval(USB_X, USB_Y, Z_DECK_BOT-PILOT_H-EPS, USB_W, USB_D, 2.,
                         Z_DECK_TOP-Z_DECK_BOT+PILOT_H+2*EPS))
    body = body.cut(cord_notch(Z_DECK_BOT-PILOT_H-EPS,
                              Z_DECK_TOP-Z_DECK_BOT+PILOT_H+2*EPS))
    body = body.cut(gothic(POWER_X, -60, 4., 10., 12., 17.))
    for a in CUP_ANGLES:
        body = body.cut(rotated(side_pocket(CUP_BOLT_R, 43., CUP_NUT_FACE-POCKET_H,
                                            CUP_BLIND, Z_DECK_TOP+EPS), a))
    for a in REAR_ANGLES:
        body = body.cut(rotated(side_pocket(REAR_BOLT_R, 39., 7., Z_BACK_END-EPS, 11.8), a))
    for x, y in PI_HOLES:
        body = body.cut(pi_pocket(x, y))
    vent = prism([(48, -1.3, 17.3), (48, 1.3, 17.3), (48, 1.3, 11.5),
                  (48, 0, 10.2), (48, -1.3, 11.5)], (12, 0, 0))
    for a in (60, 75, 90, 105, 120):
        body = body.cut(rotated(vent, a))
    return body.removeSplitter()


def rear_pilots():
    pads = prism([(48.4, -3., Z_BACK_END), (50.05, -3., Z_BACK_END),
                  (49.45, -3., Z_BACK_END+PILOT_H),
                  (48.4, -3., Z_BACK_END+PILOT_H)], (0, 6., 0))
    return [rotated(pads, a) for a in (0, 90, 180)]


def build_wall_back():
    plate = revolve([(0, 0), (R_REAR_OUT-.8, 0), (R_REAR_OUT, .8),
                     (R_REAR_OUT, Z_BACK_END), (0, Z_BACK_END)])
    plate = plate.cut(gothic(POWER_X, -57, 3., 8., 14., 13.))
    for a in REAR_ANGLES:
        plate = plate.cut(rear_counterbore(*polar(REAR_BOLT_R, a)))
    for x in (-22., 22.):
        plate = plate.cut(cyl(4.6, Z_BACK_END+2*EPS, x, 13., -EPS))
        plate = plate.cut(box(x-2.3, 13., -EPS, 4.6, 11., Z_BACK_END+2*EPS))
        plate = plate.cut(cyl(2.3, Z_BACK_END+2*EPS, x, 24., -EPS))
        plate = plate.cut(box(x-5.2, 13., 2.4, 10.4, 11., 2.6+EPS))
        plate = plate.cut(cyl(5.2, 2.6+EPS, x, 24., 2.4))
    return fuse(plate, *rear_pilots())


def placed(shape, pose):
    shape = shape.copy()
    shape.Placement = pose.multiply(shape.Placement)
    return shape


def jabra_reference():
    return fuse(*(cone(r0, r1, h, z=Z_DECK_TOP+z) for z, h, r0, r1 in JABRA_PROFILE))


def pi_reference():
    pcb = oval(0, (PI_Y0+PI_Y1)/2, PI_BOTTOM, 65, 30, 3, PCB_T)
    for x, y in PI_HOLES:
        pcb = pcb.cut(cyl(1.375, PCB_T+2*EPS, x, y, PI_BOTTOM-EPS))
    return fuse(pcb, box(-8, 11, PI_BOTTOM-3, 16, 14, 3),
                box(-24.1, 1.5, PI_BOTTOM-3, 8, 6.5, 3),
                box(-7, 1.5, PI_BOTTOM-3, 8, 6.5, 3),
                box(3.3, 1.5, PI_BOTTOM-3.5, 11.2, 7.5, 3.5),
                box(-34, 12, PI_BOTTOM-2.2, 13, 12, 2.2))


def cable(points, r):
    points = [V(*p) for p in points]
    spans = [Part.makeCylinder(r, (b-a).Length, a, b-a) for a, b in pairwise(points)]
    return fuse(*spans, *(Part.makeSphere(r, p) for p in points[1:-1]))


def otg_pigtail():
    # Right-angle overmold: the USB openings remain coaxial along X, but
    # the flexible lead enters the socket's +Y side, clear of the rear lugs.
    start = V(-15.6, USB_Y+2*OTG_BEND_R, OTG_Z)
    tangent = V(12., start.y, OTG_Z)
    mid = V(tangent.x+OTG_BEND_R/math.sqrt(2),
            start.y-OTG_BEND_R+OTG_BEND_R/math.sqrt(2), OTG_Z)
    bend_end = V(tangent.x+OTG_BEND_R, start.y-OTG_BEND_R, OTG_Z)
    end = V(bend_end.x, USB_Y+8., OTG_Z)
    path = Part.Wire([Part.makeLine(start, tangent), Part.Arc(tangent, mid, bend_end).toShape(),
                      Part.makeLine(bend_end, end)])
    profile = Part.Wire([Part.makeCircle(OTG_LEAD_R, start, V(1, 0, 0))])
    return path.makePipeShell([profile], True, False)


def cable_references():
    route = list(POWER_ROUTE)
    route.append((POWER_X, -68, POWER_Z))
    refs = {
        "UsbABoot": box(*USB_BOOT_ORIGIN, 35, 16, 8),
        "OtgUsbASocket": box(*USB_SOCKET_ORIGIN, 26, 16, 9),
        "OtgPlug": box(-24.6, -12.5, 7.7, 9, 14, 6),
        "PowerPlug": box(-7.5, -9, 11.3, 9, 10.5, 5.5),
        "OtgLead": otg_pigtail(),
        "JabraLead": cable([(-33., -26., 9.4), (*polar(44.2, CORD_ANGLE), 16.8),
                            (*polar(49.1, CORD_ANGLE), Z_DECK_BOT),
                            (*polar(49.1, CORD_ANGLE), 27.8),
                            (*polar(42.1, CORD_ANGLE), 29.)], 1.75),
        "PowerLead": cable(route, POWER_R),
    }
    # Trim the soft-lead envelopes at connector interfaces. Keep the boot,
    # housings and leads as separate, non-overlapping solids in the audit.
    for lead, plugs in (("OtgLead", ("OtgPlug", "OtgUsbASocket")),
                        ("JabraLead", ("UsbABoot",)), ("PowerLead", ("PowerPlug",))):
        for plug in plugs:
            refs[lead] = refs[lead].cut(refs[plug]).removeSplitter()
    return refs


def fasteners():
    definitions = (
        *(("Cup", *polar(CUP_BOLT_R, a), a, CUP_WASHER_SEAT+WASHER_H,
           CUP_NUT_FACE-NUT_H, CUP_BLIND, -1, 1.25) for a in CUP_ANGLES),
        *(("Rear", *polar(REAR_BOLT_R, a), a, CB_DEPTH-WASHER_H,
           7., 11.8, 1, 1.25) for a in REAR_ANGLES),
        *(("Pi", x, y, 0, PI_BOTTOM-WASHER_H, Z_DECK_TOP-POCKET_H,
           Z_DECK_TOP, 1, 1.2) for x, y in PI_HOLES),
    )
    hardware, drivers, stacks = {}, {}, {}
    counts = {k: 0 for k in ("Cup", "Rear", "Pi")}
    for group, x, y, a, head, nut_z, limit, sign, bore in definitions:
        counts[group] += 1
        name = f"{group}{counts[group]}"
        tip = head + sign*SCREW_L
        head_base = head-HEAD_H if sign > 0 else head
        washer_base = min(head, head+sign*WASHER_H)
        start, end = sorted((head, tip))
        hardware[f"{name}_Screw"] = fuse(cyl(HEAD_R, HEAD_H, x, y, head_base),
                                        cyl(SCREW_R, SCREW_L, x, y, start))
        hardware[f"{name}_Washer"] = cyl(WASHER_R, WASHER_H, x, y, washer_base).cut(
            cyl(1.1, WASHER_H+2*EPS, x, y, washer_base-EPS))
        nut = moved(rotated(hex_solid(0, 0, nut_z, NUT_AF, NUT_H), a), x, y)
        hardware[f"{name}_Nut"] = nut.cut(cyl(SCREW_R, NUT_H+2*EPS, x, y, nut_z-EPS))
        engagement = max(0., min(end, nut_z+NUT_H)-max(start, nut_z))
        stacks[name] = {"engagement_mm": engagement, "engagement_fraction": engagement/NUT_H,
                        "axial_clearance_mm": sign*(limit-tip),
                        "diametral_clearance_mm": 2*(bore-SCREW_R)}
        if group == "Cup":
            drivers[f"{name}_DriverShaft"] = cyl(DRIVER_R, DRIVER_L, x, y, head+HEAD_H)
        elif group == "Rear":
            drivers[f"{name}_DriverShaft"] = cyl(DRIVER_R, DRIVER_L, x, y, head_base-DRIVER_L)
    return hardware, drivers, stacks


def volume(a, b):
    if not a.BoundBox.intersect(b.BoundBox):
        return 0.
    common = a.common(b)
    return 0. if common.isNull() else abs(common.Volume)


def audit_nut_insertion(chassis):
    """Exact convex translational sweep of the nut OD, before installing screws."""
    corner = NUT_AF/math.sqrt(3)
    half = NUT_AF/2
    sweeps = {}
    for prefix, angles, seat, z in (("Cup", CUP_ANGLES, CUP_BOLT_R, CUP_NUT_FACE-NUT_H),
                                   ("Rear", REAR_ANGLES, REAR_BOLT_R, 7.)):
        start = seat-11.
        # The Minkowski sum of the hex and a radial line segment is this
        # elongated hex. The threaded hole is not continuous through its sweep.
        shape = prism([(start-corner, 0, z), (start-corner/2, -half, z),
                       (seat+corner/2, -half, z), (seat+corner, 0, z),
                       (seat+corner/2, half, z), (start-corner/2, half, z)], (0, 0, NUT_H))
        for i, a in enumerate(angles, 1):
            sweeps[f"{prefix}{i}_Nut"] = {
                "angle_deg": a, "start_radius_mm": start, "seat_radius_mm": seat,
                "collision_mm3": volume(chassis, rotated(shape, a)),
            }
    return len(sweeps) == 8 and all(s["collision_mm3"] == 0 for s in sweeps.values()), sweeps


def audit_insertion(cup, jabra):
    start, end = Z_DECK_TOP, 90.
    poses = [*range(90, 23, -4), start]
    samples = {str(z): volume(cup, moved(jabra, z=z-start)) for z in poses}
    sweep = []
    # Exact continuous swept union per affine segment: end cone plus a
    # cylindrical track of the segment's maximum radius.
    for z, h, r0, r1 in JABRA_PROFILE:
        base = start+z if r0 <= r1 else end+z
        track = start+z+(h if r0 <= r1 else 0)
        sweep.extend((volume(cup, cone(r0, r1, h, z=base)),
                      volume(cup, cyl(max(r0, r1), end-start, z=track))))
    return all(v == 0 for v in (*samples.values(), *sweep)), {
        "poses_mm3": samples, "continuous_segment_volumes_mm3": sweep,
    }


def retention_dimensions():
    lo = LOCK_TRAVEL+TAB_HALF+LOCK_CLEAR+LOCK_DROP+2.05
    hi = LOCK_TRAVEL+TAB_TIP-.05
    arc = (hi-lo)*TAB_IN/R_WAIST
    radial = min(min(TAB_OUT, cup_radius(z)-WALL)-max(TAB_IN, rail_inner_radius(z))
                 for z in (track_roof(lo), track_roof(hi)))
    return radial, arc


def audit_bayonet(bezel, cup, jabra):
    insertion = {str(d): [volume(moved(bezel, z=d), part) for part in (cup, jabra)]
                 for d in range(21)}
    entry_band = revolve([(TAB_IN, TAB_BOTTOM), (TAB_OUT, TAB_BOTTOM),
                          (TAB_OUT, Z_RIM), (TAB_IN, Z_RIM)])
    entry_sweep = entry_band.common(sector(arc_angle(-TAB_HALF), arc_angle(TAB_TIP),
                                           TAB_BOTTOM, Z_RIM-TAB_BOTTOM))
    entry_volumes = [volume(rotated(entry_sweep, a), cup) for a in LOCK_ANGLES]
    twist = {str(i/2): [volume(moved(rotated(bezel, i/2), z=LOCK_DROP), part)
                       for part in (cup, jabra)]
             for i in range(31)}
    settle = {str(d): [volume(moved(rotated(bezel, LOCK_DEG), z=d), part) for part in (cup, jabra)]
              for d in (0., .1, .2, LOCK_DROP)}
    # Bound every intervening pose: the stem sweeps the open runway, and
    # farther along the track the toe's upper edge is highest at full lock.
    # Pad the faceted angular ramp by 0.05 mm, below the 0.42 mm axial gap.
    stem_sweep = entry_band.common(sector(arc_angle(-TAB_HALF), arc_angle(LOCK_TRAVEL+TAB_HALF),
                                          TAB_BOTTOM, Z_RIM-TAB_BOTTOM))
    toe_sweep = entry_band.common(
         arc_ramp(LOCK_TRAVEL+TAB_HALF, LOCK_TRAVEL+TAB_TIP, TAB_BOTTOM,
                  lambda u: toe_roof(u-LOCK_TRAVEL)+.05,
                  (LOCK_TRAVEL+TAB_TIP-DWELL_ARC,)))
    twist_bounds = [volume(moved(rotated(s, a), z=LOCK_DROP), part) for s in (stem_sweep, toe_sweep)
                    for a in LOCK_ANGLES for part in (cup, jabra)]
    radial, arc = retention_dimensions()
    # Check that the *actual* locked toes meet the cup on an attempted lift.
    pull = [volume(moved(rotated(tab(), a+LOCK_DEG), z=1.), cup) for a in LOCK_ANGLES]
    overtwist = volume(rotated(bezel, LOCK_DEG+1.), cup)
    reverse = LOCK_DEG-DWELL_DEG+arc_angle(.45)
    reverse_blocked = [volume(rotated(tab(), a+reverse), rotated(detent(), a)) for a in LOCK_ANGLES]
    reverse_lifted = [volume(moved(rotated(bezel, reverse), z=LOCK_DROP), part) for part in (cup, jabra)]
    skin = revolve([(COLLAR_R-WALL, COLLAR_Z), (COLLAR_R, COLLAR_Z),
                    (R_WAIST, Z_RIM), (R_WAIST-WALL, Z_RIM)])
    deficit = skin.cut(cup)
    missing_skin = 0. if deficit.isNull() else abs(deficit.Volume)
    projection = max(0., TAB_OUT-cup_radius(TAB_BOTTOM))
    radial_clearance = cup_radius(TAB_BOTTOM)-WALL-TAB_OUT
    clear = (all(v == 0 for pair in (*insertion.values(), *twist.values(), *settle.values()) for v in pair)
             and all(v == 0 for v in (*entry_volumes, *twist_bounds)) and all(v > 0 for v in pull)
             and overtwist > 0 and radial >= 1.5 and arc >= 8.
             and all(v > 0 for v in reverse_blocked) and all(v == 0 for v in reverse_lifted)
             and missing_skin == 0. and projection == 0. and radial_clearance+1e-9 >= .3)
    return clear, {"target_order": ["SaucerCup", "JabraBody"], "insertion_mm3": insertion,
                   "entry_swept_envelope_mm3": entry_volumes, "twist_mm3": twist,
                   "lock_settle_mm3": settle,
                   "twist_swept_bound_mm3": twist_bounds,
                   "retention_radial_mm": radial, "retention_arc_mm": arc,
                   "pull_probe_mm3": pull, "positive_stop_probe_mm3": overtwist,
                   "reverse_detent_probe_mm3": reverse_blocked,
                   "lifted_reverse_probe_mm3": reverse_lifted,
                   "flat_dwell_deg": DWELL_DEG, "flat_dwell_arc_mm_at_waist": DWELL_ARC,
                   "twist_axial_lift_mm": LOCK_DROP, "detent_height_mm": DETENT_H,
                   "tab_radial_thickness_mm": TAB_OUT-TAB_IN,
                   "tab_stem_arc_mm": 2*TAB_HALF*TAB_IN/R_WAIST,
                   "track_axial_clearance_mm": LOCK_CLEAR,
                   "track_nominal_45_deg_normal_clearance_mm": LOCK_CLEAR/math.sqrt(2.),
                   "track_tangential_clearance_mm_at_waist": LOCK_CLEAR,
                   "minimum_track_radial_clearance_mm": radial_clearance,
                   "rim_track_radial_clearance_mm": R_WAIST-WALL-TAB_OUT,
                   "entry_gap_deg": arc_angle(ENTRY_END+TAB_HALF+LOCK_CLEAR),
                   "outer_skin_missing_mm3": missing_skin,
                   "max_tab_projection_past_local_cup_mm": projection}


def section_dimensions():
    hex_corner = POCKET_AF/math.sqrt(3)
    return {
        "rear_shell": WALL, "cup_shell": WALL, "deck": Z_DECK_TOP-Z_DECK_BOT,
        "cup_screw_bearing": CUP_WASHER_SEAT-Z_DECK_TOP,
        "cup_nut_bearing": Z_DECK_TOP-CUP_NUT_FACE,
        "cup_nut_radial_wall": rear_radius(CUP_NUT_FACE-POCKET_H)-CUP_BOLT_R-hex_corner,
        "cup_blind_cap": CUP_BLIND-14.,
        "rear_nut_bearing": 7.-Z_BACK_END,
        "rear_blind_cap": 14.-11.8,
        "rear_nut_radial_wall": R_REAR_OUT-REAR_BOLT_R-hex_corner,
        "pi_hex_wall": 4.83-hex_corner, "pi_bore_exit_wall": 3.4-1.2,
        "rear_washer_land": Z_BACK_END-CB_DEPTH,
        "bayonet_tab_radial": TAB_OUT-TAB_IN, "bayonet_load_bearing_rail_axial": 2.05,
        "bayonet_slot_wall_below_track": TRACK_FLOOR-(Z_DECK_TOP+FLANGE_H),
        "bayonet_closed_outer_skin": WALL,
        "vent_web": 2*(rear_radius(10.2)-WALL)*math.sin(math.radians(7.5))-2.6,
    }


def audit_sections(wall):
    sections = section_dimensions()
    checked = {k: {"mm": v, "minimum_mm": (10. if k == "vent_web" else 2.),
                   "clear": v+1e-9 >= (10. if k == "vent_web" else 2.)}
               for k, v in sections.items()}
    entry = [volume(wall, cyl(4.6-EPS, Z_BACK_END, x, 13)) for x in (-22., 22.)]
    checked["keyhole_entries"] = {"residual_mm3": entry, "clear": all(v == 0 for v in entry)}
    keyhole_to_pi = PI_BOTTOM-3.5-Z_BACK_END  # conservative: lowest modeled package, not just PCB
    checked["keyhole_to_pi_z_clearance_mm"] = {
        "mm": keyhole_to_pi, "pcb_only_mm": PI_BOTTOM-Z_BACK_END,
        "minimum_mm": 7., "clear": keyhole_to_pi+1e-9 >= 7.,
    }
    return all(c["clear"] for c in checked.values()), checked


def print_pose(name, shape):
    if name == "FrontBezel":
        return placed(shape, App.Placement(V(0, 0, Z_FRONT), App.Rotation(V(1, 0, 0), 180)))
    if name == "RearChassis":
        return placed(shape, App.Placement(V(0, 0, Z_DECK_TOP), App.Rotation(V(1, 0, 0), 180)))
    if name == "SaucerCup":
        return moved(shape, z=-Z_DECK_TOP)
    return shape.copy()


def mesh_report(name, shape, path):
    MeshPart.meshFromShape(Shape=print_pose(name, shape), LinearDeflection=.05,
                           AngularDeflection=.18, Relative=False).write(str(path))
    mesh = Mesh.Mesh(str(path))
    report = {"solid": mesh.isSolid(), "components": mesh.countComponents(),
              "non_manifolds": mesh.hasNonManifolds(), "self_intersections": mesh.hasSelfIntersections(),
              "z_min_mm": mesh.BoundBox.ZMin, "facets": mesh.CountFacets}
    report["clear"] = (report["solid"] and report["components"] == 1
                       and not report["non_manifolds"] and not report["self_intersections"]
                       and abs(report["z_min_mm"]) < .001)
    return report


_PART_COLORS = {
    "FrontBezel": (.83, .78, .71),
    "SaucerCup": (.20, .22, .25),
    "RearChassis": (.18, .20, .23),
    "WallBackplate": (.14, .16, .19),
    "JabraBody": (.09, .10, .11),
    "PiZero2W": (.16, .45, .24),
}


def document(enclosure, internals, fastener_parts, drivers):
    doc = App.newDocument(DOC_NAME)
    exports = []
    groups = (("Enclosure", enclosure), ("Hardware_Internal", internals),
              ("Fasteners", fastener_parts), ("Audit_Tools", drivers))
    for group_name, parts in groups:
        group = doc.addObject("App::DocumentObjectGroup", group_name)
        for name, shape in parts.items():
            feature = doc.addObject("Part::Feature", name)
            feature.Shape = shape
            group.addObject(feature)
            if App.GuiUp:
                feature.ViewObject.ShapeColor = _PART_COLORS.get(name, (.19, .20, .22))
                feature.ViewObject.Visibility = name in _PART_COLORS
            if group_name == "Enclosure":
                exports.append(feature)
        if App.GuiUp and group_name in ("Fasteners", "Audit_Tools"):
            group.ViewObject.Visibility = False
    doc.recompute()
    return doc, exports


GATES = ("brep_valid", "static_interference_clear", "jabra_insertion_sweep_clear",
         "bayonet_engage_clear", "nut_insertion_sweep_clear", "fastener_stack_clear", "minimum_wall_clear",
         "mesh_topology_clear")


def build_all(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = dict.fromkeys(GATES, False)
    audit.update(design=DOC_NAME, export_status="not_published", not_run=list(GATES),
                 dimensions_mm={"max_diameter": 2*R_WAIST, "rear_diameter": 2*R_REAR_OUT,
                                "wall_mount_depth": Z_FRONT, "pinless_bay_depth": Z_DECK_BOT-Z_BACK_END})

    def record(name, result):
        audit[name] = result
        audit["not_run"].remove(name)

    def require(names):
        failed = [name for name in names if not audit[name]]
        if failed:
            raise RuntimeError("Final export blocked: " + ", ".join(failed))

    try:
        bezel, cup, chassis = build_bezel(), build_cup(), build_chassis()
        wall = build_wall_back()
        audit["rear_bolt_angles_deg"] = REAR_ANGLES
        audit["cup_bolt_angles_deg"] = CUP_ANGLES
        audit["otg_layout_mm"] = {
            "plug_origin": [-24.6, -12.5, 7.7], "plug_size": [9., 14., 6.],
            "boot_origin": USB_BOOT_ORIGIN, "boot_size_xyz": [35., 16., 8.],
            "socket_origin": USB_SOCKET_ORIGIN, "socket_size_xyz": [26., 16., 9.],
            "lead_z": OTG_Z, "lead_diameter": 2*OTG_LEAD_R, "bend_radius": OTG_BEND_R,
            "deck_slot_xy": [USB_W, USB_D],
        }
        printable = {"FrontBezel": bezel, "SaucerCup": cup, "RearChassis": chassis,
                     "WallBackplate": wall}
        enclosure = {**printable, "FrontBezel": rotated(bezel, LOCK_DEG)}
        jabra = jabra_reference()
        hardware, drivers, stacks = fasteners()
        internals = {"JabraBody": jabra, "PiZero2W": pi_reference(), **cable_references()}
        assembly = {**enclosure, **internals, **hardware}
        audit["brep_parts"] = {
            group: {name: not s.isNull() and s.isValid() and len(s.Solids) == 1 and s.Volume > 0
                    for name, s in items.items()}
            for group, items in (("Enclosure", enclosure), ("Hardware_Internal", internals),
                                 ("Fasteners", hardware), ("Audit_Tools", drivers))
        }
        record("brep_valid", all(v for items in audit["brep_parts"].values() for v in items.values()))
        require(("brep_valid",))
        audit["static_mm3"] = {f"{a} vs {b}": volume(assembly[a], assembly[b])
                              for a, b in combinations(assembly, 2)}
        record("static_interference_clear", all(v == 0 for v in audit["static_mm3"].values()))
        clear, audit["insertion"] = audit_insertion(cup, jabra)
        record("jabra_insertion_sweep_clear", clear)
        clear, audit["bayonet"] = audit_bayonet(bezel, cup, jabra)
        record("bayonet_engage_clear", clear)
        clear, audit["nut_insertion"] = audit_nut_insertion(chassis)
        record("nut_insertion_sweep_clear", clear)
        audit["fasteners"] = stacks
        # Cup is installed before the Jabra/bezel; rear screws are accessible
        # with the complete assembly.
        audit["driver_interferences_mm3"] = {
            f"{driver} vs {n}": volume(tool, assembly[n]) for driver, tool in drivers.items()
            for n in (("SaucerCup", "RearChassis") if driver.startswith("Cup") else assembly)
        }
        record("fastener_stack_clear", len(stacks) == 12 and len(drivers) == 8 and all(
            s["engagement_fraction"]+1e-9 >= .9 and s["axial_clearance_mm"]+1e-9 >= .3
            and s["diametral_clearance_mm"]+1e-9 >= .3 for s in stacks.values()
        ) and all(v == 0 for v in audit["driver_interferences_mm3"].values()))
        clear, audit["critical_sections"] = audit_sections(wall)
        record("minimum_wall_clear", clear)
        require(GATES[:-1])
        with TemporaryDirectory(prefix=".saucer-final-", dir=out_dir) as temp:
            stage = Path(temp)
            audit["meshes"] = {n: mesh_report(n, s, stage/f"{n}.stl") for n, s in printable.items()}
            record("mesh_topology_clear", len(audit["meshes"]) == 4 and all(
                m["clear"] for m in audit["meshes"].values()))
            require(GATES)
            stls = out_dir/"stl_final"
            expected = {f"{name}.stl" for name in printable} | {"PRINTER_SPEC_EMAIL.txt"}
            if stls.exists() and any(p.name not in expected or not p.is_file() for p in stls.iterdir()):
                raise RuntimeError("stl_final contains other items; nothing was removed or published")
            doc, features = document(enclosure, internals, hardware, drivers)
            Part.export(features, str(stage/f"{DOC_NAME}.step"))
            doc.saveCopy(str(stage/f"{DOC_NAME}.FCStd"))
            stls.mkdir(exist_ok=True)
            audit["export_status"] = "publishing"
            for name in printable:
                (stage/f"{name}.stl").replace(stls/f"{name}.stl")
            for suffix in (".step", ".FCStd"):
                (stage/f"{DOC_NAME}{suffix}").replace(out_dir/f"{DOC_NAME}{suffix}")
            audit["export_status"] = "published"
    except Exception as exc:
        if audit["export_status"] == "publishing":
            audit["export_status"] = "publish_failed_may_be_partial"
        audit["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        audit["all_clear"] = all(audit[g] for g in GATES)
        (out_dir/"geometry-audit-final.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    print(json.dumps(build_all(Path(__file__).resolve().parent), indent=2))
