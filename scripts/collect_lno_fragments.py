#!/usr/bin/env python
"""Collect LNO-AFQMC fragment output files into one LNO summary file.

Every fragment run by trot.lnoafqmc writes its log to fragment.out{i} and ends it with a
"Fragment{i} Results" block. When a calculation is split over several jobs, each job only
summarizes its own fragments. This script reads the fragment files of all jobs and writes
the combined summary in the format of trot.lnoafqmc.io.write_lno_result.

Usage:
    python collect_lno_fragments.py                      # fragment.out* in the current directory
    python collect_lno_fragments.py job1 job2 job3       # several job directories
    python collect_lno_fragments.py -r run_dir           # run_dir and all its subdirectories
    python collect_lno_fragments.py job*/fragment.out*   # explicit files
    python collect_lno_fragments.py job1 job2 -o lno_result.out --nfrag 112

Notes:
  * The fragment index is taken from the "Fragment{i} Results" header, not from the file name.
  * If a fragment appears in more than one file, the most recently modified file is used.
  * Files without a results block (unfinished or crashed fragments) are skipped with a warning.
  * A fragment whose AFQMC energy or error is nan is kept, as the driver does, and reported.
  * The table lists the AFQMC fragment energies of the results blocks (5 decimals). The totals
    use the 6-decimal values of the "Final AFQMC/... fragment energy" lines of the logs when
    these agree with the results blocks.
  * The loop wall time of the individual jobs is not stored in the fragment files; it is
    reported as sum(t(wait) + t(AFQMC)), which is what the fragment loop spends.
"""

import argparse
import glob
import math
import os
import re
import sys

FLOAT = r"[-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
RE_HEADER = re.compile(r"^=+ Fragment(\d+) Results =+\s*$", re.M)
RE_NAME = re.compile(r"LNO Fragment (.+)")
RE_SIZE = re.compile(r"LNO-Active Space electrons:\s*(.+?)\s*\|\s*orbitals:\s*(.+)")
RE_EMP = re.compile(rf"LNO-MP2 Fragment Energy:\s*({FLOAT})")
RE_ECC = re.compile(rf"LNO-CCSD Fragment Energy:\s*({FLOAT})")
RE_EQMC = re.compile(rf"LNO-AFQMC Fragment Energy:\s*({FLOAT})\s*\+/-\s*({FLOAT})")
RE_TCC = re.compile(rf"LNO-CCSD Fragment Time:\s*({FLOAT})")
RE_TWAIT = re.compile(rf"LNO-CCSD Fragment Wait:\s*({FLOAT})")
RE_TQMC = re.compile(rf"LNO-AFQMC Fragment Time:\s*({FLOAT})")
RE_FINAL = re.compile(rf"Final AFQMC/\S+ fragment energy:\s*({FLOAT})\s*\+/-\s*({FLOAT})")
RE_THRESH = re.compile(r"^\s*lno_thresh\s*=\s*\[(.*?)\]", re.M)


def warn(msg):
    print(f"WARNING: {msg}", file=sys.stderr)


def find_files(paths, pattern, recursive):
    files = []
    for p in paths:
        if os.path.isdir(p):
            if recursive:
                for root, _, _ in os.walk(p):
                    files += glob.glob(os.path.join(glob.escape(root), pattern))
            else:
                files += glob.glob(os.path.join(glob.escape(p), pattern))
        elif os.path.isfile(p):
            files.append(p)
        else:
            matched = glob.glob(p)
            if not matched:
                warn(f"{p}: no such file or directory")
            files += matched
    return sorted(set(os.path.abspath(f) for f in files if os.path.isfile(f)))


def parse_fragment(path):
    """Return the results of one fragment file as a dict, or None if it has no results block."""
    with open(path, errors="replace") as f:
        text = f.read()
    headers = list(RE_HEADER.finditer(text))
    if not headers:
        return None
    head = headers[-1]
    log, block = text[: head.start()], text[head.end() :]

    def get(regex, what):
        m = regex.search(block)
        if m is None:
            raise ValueError(f"{path}: no '{what}' line in the results block")
        return m

    size = get(RE_SIZE, "LNO-Active Space")
    eqmc = get(RE_EQMC, "LNO-AFQMC Fragment Energy")
    frag = {
        "idx": int(head.group(1)),
        "name": get(RE_NAME, "LNO Fragment").group(1).strip(),
        "nelec": [int(x) for x in re.findall(r"\d+", size.group(1))],
        "norb": [int(x) for x in re.findall(r"\d+", size.group(2))],
        "emp": float(get(RE_EMP, "LNO-MP2 Fragment Energy").group(1)),
        "ecc": float(get(RE_ECC, "LNO-CCSD Fragment Energy").group(1)),
        "eqmc": float(eqmc.group(1)),
        "err": float(eqmc.group(2)),
        "eqmc_sum": float(eqmc.group(1)),
        "err_sum": float(eqmc.group(2)),
        "t_cc": float(get(RE_TCC, "LNO-CCSD Fragment Time").group(1)),
        "t_wait": float(get(RE_TWAIT, "LNO-CCSD Fragment Wait").group(1)),
        "t_qmc": float(get(RE_TQMC, "LNO-AFQMC Fragment Time").group(1)),
        "thresh": None,
        "path": path,
    }

    # the log carries one more digit than the results block; use it in the totals when the two agree
    final = RE_FINAL.findall(log)
    if final:
        e, err = float(final[-1][0]), float(final[-1][1])
        if abs(e - frag["eqmc"]) <= 0.6e-5 and abs(err - frag["err"]) <= 0.6e-5:
            frag["eqmc_sum"], frag["err_sum"] = e, err

    thresh = RE_THRESH.findall(log)
    if thresh:
        frag["thresh"] = "[" + ", ".join(x.strip() for x in thresh[-1].split(",")) + "]"
    return frag


def size_str(norb):
    """(301, 311) -> '[301 311]' and 120 -> '120', as numpy prints them in write_lno_result."""
    if len(norb) == 1:
        return str(norb[0])
    width = max(len(str(n)) for n in norb)
    return "[" + " ".join(str(n).rjust(width) for n in norb) + "]"


def write_summary(path, frags, thresh_str, nfiles):
    e_mp = sum(f["emp"] for f in frags)
    e_cc = sum(f["ecc"] for f in frags)
    e_qmc = sum(f["eqmc_sum"] for f in frags)
    e_qmc_err = math.sqrt(sum(f["err_sum"] ** 2 for f in frags))
    tot_cc = sum(f["t_cc"] for f in frags)
    tot_qmc = sum(f["t_qmc"] for f in frags)
    tot_wait = sum(f["t_wait"] for f in frags)
    lno_max = max(max(f["norb"]) for f in frags)
    serial = tot_cc + tot_qmc
    loop_time = tot_wait + tot_qmc
    hidden = tot_cc - tot_wait

    width = 120
    lines = [
        "=" * width,
        f'{"LNO-AFQMC Results":^{width}}',
        "=" * width,
        f'{"Num":>4s}  {"Fragment":>16s}  {"LAS SIZE":>10s}  {"E(MP2)":>10s}  {"E(CCSD)":>10s}  '
        f'{"E(AFQMC)":>10s}  {"Error":>8s}  {"t(CCSD)":>8s}  {"t(wait)":>8s}  {"t(AFQMC)":>8s}',
        "-" * width,
    ]
    for f in frags:
        lines.append(
            f"{f['idx']:4d}  {f['name']:>16s}  {size_str(f['norb']):10s}  "
            f"{f['emp']:10.8f}  {f['ecc']:10.8f}  {f['eqmc']:10.5f}  {f['err']:8.5f}  "
            f"{f['t_cc']:8.2f}  {f['t_wait']:8.2f}  {f['t_qmc']:8.2f}"
        )
    lines += [
        "-" * width,
        f'{"Summarize Fragments":^{width}}',
        "-" * width,
        f'{"LNO-Thresh":<20} {"Max LAS":>8} {"E[MP2]":>12} {"E[CCSD]":>12} '
        f'{"E[AFQMC]":>10} {"Err[AFQMC]":>10} {"CCSD-Time":>10} {"AFQMC-Time":>10}',
        f"{thresh_str:<20} {lno_max:>8} {e_mp:>12.8f} {e_cc:>12.8f} "
        f"{e_qmc:>10.5f} {e_qmc_err:>10.5f} {tot_cc:>10.2f} {tot_qmc:>10.2f}",
        "-" * width,
        f'{"Pipeline (collected from " + str(nfiles) + " fragment files)":^{width}}',
        "-" * width,
        f'{"Loop wall time":<28} {loop_time:>10.2f} s',
        f'{"Serial equivalent (CPU+GPU)":<28} {serial:>10.2f} s',
        f'{"CPU time hidden behind GPU":<28} {hidden:>10.2f} s '
        f"({100.0 * hidden / tot_cc if tot_cc > 0 else 0.0:.1f}%)",
        f'{"Speedup vs serial":<28} {serial / loop_time if loop_time > 0 else 0.0:>10.2f} x',
        "=" * width,
        "",
        "",
        "=" * 80,
        f"E(LNO-MP2)   = {e_mp:.8f}",
        f"E(LNO-CCSD)  = {e_cc:.8f}",
        f"E(LNO-AFQMC) = {e_qmc:.6f} +/- {e_qmc_err:.6f}",
        f"Loop wall time:              {loop_time:.2f} s",
        "=" * 80,
        f"LNO-AFQMC correlation energy {e_qmc:.6f} +/- {e_qmc_err:.6f}",
    ]
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")
    return e_mp, e_cc, e_qmc, e_qmc_err


def main():
    parser = argparse.ArgumentParser(
        description="Collect LNO-AFQMC fragment output files into one LNO summary file.",
        epilog="See the docstring at the top of this file for examples.",
    )
    parser.add_argument("paths", nargs="*", default=["."],
                        help="job directories and/or fragment output files (default: current directory)")
    parser.add_argument("-o", "--output", default="lno_summary.out",
                        help="summary file to write (default: lno_summary.out)")
    parser.add_argument("-p", "--pattern", default="fragment.out*",
                        help="file name pattern searched in each directory (default: 'fragment.out*')")
    parser.add_argument("-r", "--recursive", action="store_true",
                        help="also search the subdirectories of each directory")
    parser.add_argument("-n", "--nfrag", type=int, default=None,
                        help="total number of fragments, to report the missing ones "
                             "(default: the largest fragment index found)")
    args = parser.parse_args()

    files = find_files(args.paths, args.pattern, args.recursive)
    if not files:
        sys.exit(f"no file matching '{args.pattern}' found in: {' '.join(args.paths)}")

    found = {}
    nskipped = 0
    for path in files:
        try:
            frag = parse_fragment(path)
        except ValueError as e:
            warn(f"{e}; skipped")
            nskipped += 1
            continue
        if frag is None:
            warn(f"{path}: no 'Fragment Results' block (unfinished?); skipped")
            nskipped += 1
            continue
        old = found.get(frag["idx"])
        if old is not None:
            keep, drop = (frag, old) if os.path.getmtime(path) >= os.path.getmtime(old["path"]) else (old, frag)
            warn(f"fragment {frag['idx']} found in two files; using the newer one\n"
                 f"         used:    {keep['path']}\n         ignored: {drop['path']}")
            frag = keep
        found[frag["idx"]] = frag
    if not found:
        sys.exit("no finished fragment found")

    frags = [found[i] for i in sorted(found)]
    nfrag = args.nfrag if args.nfrag is not None else frags[-1]["idx"]
    missing = [i for i in range(1, nfrag + 1) if i not in found]
    if missing:
        warn(f"{len(missing)} of {nfrag} fragments missing: {' '.join(map(str, missing))}")

    bad = [f["idx"] for f in frags if not (math.isfinite(f["eqmc"]) and math.isfinite(f["err"]))]
    if bad:
        warn(f"non-finite AFQMC energy or error in fragment(s) {' '.join(map(str, bad))}; "
             "the totals are not finite either")

    thresholds = sorted({f["thresh"] for f in frags if f["thresh"] is not None})
    if len(thresholds) > 1:
        warn(f"fragments were run with different LNO thresholds: {' '.join(thresholds)}")
    thresh_str = thresholds[0] if len(thresholds) == 1 else ("mixed" if thresholds else "unknown")

    e_mp, e_cc, e_qmc, e_qmc_err = write_summary(args.output, frags, thresh_str, len(frags))
    ndirs = len({os.path.dirname(f["path"]) for f in frags})
    print(f"collected {len(frags)} fragment{'' if len(frags) == 1 else 's'} from {ndirs} director{'y' if ndirs == 1 else 'ies'}"
          + (f" ({nskipped} file{'' if nskipped == 1 else 's'} skipped)" if nskipped else "")
          + (f", {len(missing)} missing" if missing else ""))
    print(f"E(LNO-MP2)   = {e_mp:.8f}")
    print(f"E(LNO-CCSD)  = {e_cc:.8f}")
    print(f"E(LNO-AFQMC) = {e_qmc:.6f} +/- {e_qmc_err:.6f}")
    print(f"written to {args.output}")


if __name__ == "__main__":
    main()
