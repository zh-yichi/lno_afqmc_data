"""
Render the natural-orbital cube files in cubes/ with VESTA (copied from trot_lab/experiment/feh2o).

VESTA only exports images from its GUI, so each cube briefly opens a VESTA window on $DISPLAY.
For every <name>.cube this writes <name>.vesta (the scene: isosurface at +/-ISO, both signs)
and <name>.png next to it. One VESTA instance is started; each launcher call forwards its
commands to it (open scene, export image, close tab), and it is killed at the end.

    python plot_vesta.py [tag ...] [--cube-dir DIR] [--iso 0.05] [--width 11] [--atom-scale 1.0] [--bond-radius 0.2]
                         [--only SUBSTRING] [--suffix _test] [--force] [--style FILE.vesta] [--keep-scene]

For the paper figures (step 3 of README.md) every system is rendered with the scene of a user-tuned
VESTA session, style_5a.vesta (both 5a states) or style_ts.vesta (both TS states):
    python plot_vesta.py --cube-dir <sys>/cubes_view --style style_5a.vesta --keep-scene --width 18 --force
--style transplants the element radii/colours (ATOMT), the bond search list (SBOND, with the C-N cutoff
raised to 2.05 A so the N_alpha-C_ipso contact of the transition states is drawn), the isosurface level
and the display style; --keep-scene also takes its rotation.  --width is the width of the exported
picture in angstrom: it must exceed the extent of the molecule (about 16 A here) or the ligands are cut.
"""

import glob
import os
import re
import subprocess
import sys
import time

VESTA = "/opt/VESTA/VESTA"
HERE = os.path.dirname(os.path.abspath(__file__))
CUBE_DIR = os.path.abspath(sys.argv[sys.argv.index("--cube-dir") + 1]) if "--cube-dir" in sys.argv else os.path.join(HERE, "cubes")


def _opt(flag, default):
    argv = sys.argv
    return type(default)(argv[argv.index(flag) + 1]) if flag in argv else default


ISO = _opt("--iso", 0.05)  # isosurface level, orbital amplitude (1/bohr^3/2)
WIDTH = _opt("--width", 11.0)  # angstrom shown across the graphics window
ATOM_SCALE = _opt("--atom-scale", 1.0)  # multiply VESTA's atom radii
BOND_RADIUS = _opt("--bond-radius", 0.2)  # bond cylinder radius / angstrom (VESTA default 0.2)
ONLY = _opt("--only", "")  # render only cubes whose name contains this substring
SUFFIX = _opt("--suffix", "")  # appended to the png / vesta file names
STYLE = _opt("--style", "")  # a .vesta file whose atom radii, bond list, isosurface and display style are reused
ISO_GIVEN = "--iso" in sys.argv
SCALE = 2  # image size multiplier
FORCE = "--force" in sys.argv
KEEP_SCENE = "--keep-scene" in sys.argv  # take the rotation from the --style file instead of the default view
_skip = {sys.argv[i + 1] for i, a in enumerate(sys.argv) if a in ("--iso", "--width", "--cube-dir", "--atom-scale", "--bond-radius", "--only", "--suffix", "--style") and i + 1 < len(sys.argv)}
TAGS = [a for a in sys.argv[1:] if not a.startswith("--") and a not in _skip]


def _kill_vesta():
    for name in ("VESTA-gui", "VESTA"):
        subprocess.run(["pkill", "-x", name], check=False)


def start_gui():
    """
    Start the VESTA GUI instance the later launcher calls talk to. The launcher that starts the
    GUI only returns when the GUI exits, so it is left running in the background.
    """
    _kill_vesta()
    time.sleep(1)
    proc = subprocess.Popen(
        [VESTA], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=CUBE_DIR,
        start_new_session=True,
    )
    time.sleep(5)
    if proc.poll() is not None:
        raise RuntimeError("VESTA GUI exited immediately; is $DISPLAY set?")
    return proc


def vesta_cmd(args, timeout=60):
    """
    Send a command to the running VESTA instance. The launcher forwards it over VESTA's socket
    and returns at once; VESTA executes it asynchronously.
    """
    subprocess.run(
        [VESTA] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=CUBE_DIR,
        timeout=timeout, check=False, start_new_session=True,
    )


def wait_file(path, timeout):
    """True once `path` exists and its size has stopped changing."""
    t0, size = time.time(), -1
    while time.time() - t0 < timeout:
        time.sleep(1.0)
        if os.path.exists(path):
            new = os.path.getsize(path)
            if new > 0 and new == size:
                return True
            size = new
    return False


_WARM = False


def image_ok(png):
    """A sound export: lit (not the uniformly dark frame VESTA sometimes draws) and nothing touching
    the frame edge (an export grabbed before the view was rescaled is stretched and clipped)."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return True
    a = np.asarray(Image.open(png).convert("L"))
    ink = a < 245
    if not ink.any() or a[ink].mean() < 90:
        return False
    ys, xs = np.where(ink)
    return ys.min() > 0 and xs.min() > 0 and ys.max() < a.shape[0] - 1 and xs.max() < a.shape[1] - 1


def export(scene, png, settle=6, tries=4):
    """
    Open `scene` in VESTA and export it to `png`. -export_img grabs the graphics window even if the
    isosurface is still being drawn ("invalid image" and no file), so wait before exporting and
    retry with a longer wait if nothing appears. The very first scene opened in a fresh VESTA instance
    is drawn without its lighting (a uniformly dark frame), so the first scene is opened once, closed
    and opened again before anything is exported.  Every export is checked with image_ok and redone
    (reopened, longer wait) when it is dark, stretched or clipped.
    """
    global _WARM
    if not _WARM:
        vesta_cmd(["-open", scene])
        time.sleep(settle)
        vesta_cmd(["-close", scene])
        time.sleep(2)
        _WARM = True
    for attempt in range(tries):
        if os.path.exists(png):
            os.remove(png)
        vesta_cmd(["-open", scene])
        time.sleep(settle * (attempt + 1))
        vesta_cmd(["-scale_width_to", str(WIDTH)])
        time.sleep(settle * (attempt + 1))
        for i in range(tries):
            vesta_cmd(["-export_img", png, f"scale={SCALE}"])
            if wait_file(png, 20):
                break
            time.sleep(settle)
        vesta_cmd(["-close", scene])
        time.sleep(2)
        if os.path.exists(png) and image_ok(png):
            return png
        print(f"  export of {os.path.basename(png)} was dark/clipped, retrying")
    raise RuntimeError(f"VESTA did not produce a sound {png}")


def _block(text, key, last=True):
    """(start, end) of the lines of block `key` (from the key line to the line before the next ALL-CAPS key)."""
    idx = text.rindex("\n" + key + "\n") + 1 if last else text.index(key + "\n")
    end = idx + len(key) + 1
    while end < len(text):
        nl = text.find("\n", end)
        line = text[end:nl if nl >= 0 else len(text)]
        if re.match(r"^[A-Z][A-Z0-9_]*(\s|$)", line) and not re.match(r"^[A-Z][a-z]", line):
            break
        end = nl + 1 if nl >= 0 else len(text)
    return idx, end


def apply_style(text, style_file):
    """Transplant the element table (ATOMT), bond search list (SBOND) and the whole display-style tail
    (STYLE ... end: isosurface, lights, sizes, colours) of a user-made scene into the template."""
    with open(style_file) as f:
        st = f.read()
    for key in ("ATOMT", "SBOND"):
        a, b = _block(text, key)
        c, d = _block(st, key)
        text = text[:a] + st[c:d] + text[b:]
    a = text.rindex("\nSTYLE\n") + 1
    c = st.rindex("\nSTYLE\n") + 1
    text = text[:a] + st[c:]
    # per-site radii (SITET) of the template would override the element radii: set them from the style's ATOMT
    c, d = _block(st, "ATOMT")
    elem_r = {}
    for line in st[c:d].splitlines()[1:]:
        f = line.split()
        if len(f) >= 3 and f[0].isdigit() and int(f[0]) > 0:
            elem_r[f[1]] = float(f[2])
    a, b = _block(text, "SITET")
    lines = text[a:b].splitlines()
    for i, line in enumerate(lines[1:], 1):
        f = line.split()
        if len(f) >= 3 and f[0].isdigit() and int(f[0]) > 0:
            el = re.match(r"[A-Z][a-z]?", f[1]).group(0)
            if el in elem_r:
                lines[i] = re.sub(r"^(\s*\d+\s+\S+\s+)\d+\.\d+", lambda m: f"{m.group(1)}{elem_r[el]:.4f}", line)
    text = text[:a] + "\n".join(lines) + "\n" + text[b:]
    # draw the forming N-C contact of the transition states (1.88-1.98 A; VESTA's default C-N cutoff is 1.79 A)
    text = re.sub(r"(\n\s*\d+\s+C\s+N\s+0\.00000\s+)\d\.\d+", r"\g<1>2.05000", text)
    # the view: with --keep-scene the rotation (SCENE block) of the style file is used, i.e. the view the
    # style was saved with (all cubes of one system share the same viewing frame, so it carries over);
    # otherwise the default view (identity SCENE) down the third axis of the cube
    a, b = _block(text, "SCENE")
    if KEEP_SCENE:
        c, d = _block(st, "SCENE")
        text = text[:a] + st[c:d] + text[b:]
    else:
        text = text[:a] + "SCENE\n 1.000000  0.000000  0.000000  0.000000\n 0.000000  1.000000  0.000000  0.000000\n 0.000000  0.000000  1.000000  0.000000\n 0.000000  0.000000  0.000000  1.000000\n  0.000   0.000\n  0.000\n" + text[b:]
    return text


def scene_template(cube):
    """A .vesta scene VESTA itself writes for `cube`; reused for every cube of the same grid."""
    tmpl = os.path.join(CUBE_DIR, "_template.vesta")
    if not os.path.exists(tmpl) or FORCE:
        vesta_cmd(["-open", cube, "-save", tmpl, "-close", cube])
        if not wait_file(tmpl, 60):
            raise RuntimeError(f"VESTA did not write {tmpl}")
    with open(tmpl) as f:
        text = f.read()
    if STYLE:
        text = apply_style(text, STYLE)
        with open(os.path.join(CUBE_DIR, "_template_styled.vesta"), "w") as f:
            f.write(text)
    return text


def write_scene(template, cube, vesta_file):
    """Point the template at `cube` and set the isosurface level (VESTA draws both signs)."""
    s = re.sub(r"(IMPORT_DENSITY 1\n\+1\.000000 ).*\n", r"\g<1>" + os.path.basename(cube) + "\n", template)
    # ISURF block: "  1   0  <level> 255 255   0 127 255" -> replace the level (kept from --style unless --iso given)
    if ISO_GIVEN or not STYLE:
        s = re.sub(r"(ISURF\n\s*1\s+\d+\s+)[\d.Ee+-]+", r"\g<1>" + f"{ISO:.6f}", s)
        assert f"{ISO:.6f}" in s, "template edit failed"
    assert os.path.basename(cube) in s, "template edit failed"
    if ATOM_SCALE != 1.0:  # SITET (per site) and ATOMT (per element): label, radius, colours
        def _scale(m):
            return f"{m.group(1)}{float(m.group(2)) * ATOM_SCALE:.4f}"
        for block in ("SITET", "ATOMT"):
            start = s.rindex(block + "\n") + len(block) + 1  # the last (filled) block; an empty one comes first
            end = s.index("\n", s.index("\n  0 ", start))  # the terminating "  0 ..." line
            s = s[:start] + re.sub(r"(^\s*\d+\s+\S+\s+)(\d+\.\d+)", _scale, s[start:end], flags=re.M) + s[end:]
    if BOND_RADIUS != 0.2:
        s = re.sub(r"(\n\s*\d+\s+\S+\s+\S+\s+[\d.]+\s+[\d.]+\s+\d\s+\d\s+\d\s+\d\s+\d\s+)0\.200", lambda m: m.group(1) + f"{BOND_RADIUS:.3f}", s)
        s = s.replace("BONDP\n  1  16  0.200", f"BONDP\n  1  16  {BOND_RADIUS:.3f}")
    with open(vesta_file, "w") as f:
        f.write(s)


def main():
    cubes = sorted(glob.glob(os.path.join(CUBE_DIR, "*.cube")))
    if TAGS:
        cubes = [c for c in cubes if os.path.basename(c).split("_")[0] in TAGS]
    if ONLY:
        cubes = [c for c in cubes if ONLY in os.path.basename(c)]
    if not cubes:
        sys.exit(f"no cube files in {CUBE_DIR}")
    start_gui()
    template = scene_template(cubes[0])
    for cube in cubes:
        base = os.path.splitext(cube)[0]
        png, vesta_file = base + SUFFIX + ".png", base + SUFFIX + ".vesta"
        if os.path.exists(png) and not FORCE:
            print(f"keep {os.path.basename(png)}")
            continue
        write_scene(template, cube, vesta_file)
        export(vesta_file, png)
        print(f"wrote {os.path.basename(png)}")
    _kill_vesta()


if __name__ == "__main__":
    main()
