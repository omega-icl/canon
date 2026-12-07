#!/usr/bin/env python3
# Copyright (C) Benoit Chachuat, Imperial College London.
# All Rights Reserved.
# This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
# SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
"""select_models.py -- a set of models for bench.py, from MINLPLib (https://minlplib.org) and from local files.

    python tools/bench/select_models.py --fetch [--per-cell 3] [--max-vars 200] [-o models.csv]
    python tools/bench/select_models.py --names ex1221,ex7_2_2 --local-dir test/MINLGO -o models_local.csv

Reads the instance table of MINLPLib (instancedata.csv: one line per instance, with its sizes, classes of
functions, operators, and best known primal and dual bounds), keeps the instances that pass the filters, sorts them
in classes and size bands, draws --per-cell of them in each (class, band) with a fixed seed, downloads their files,
and writes the list that bench.py takes: name, file, class, band, sense, primal, dual and sizes.

Table:
    --instancedata FILE   the table (default: minlplib/instancedata.csv beside this script)
    --fetch               download the table if it is not there, and the files of the instances selected
    --format gms|nl|mod   format of the instance files (default gms)
    --dir DIR             directory of the instance files (default: minlplib/<format> beside this script)
Filters (an instance must pass all):
    --include-convex      also the instances marked convex (default: nonconvex only)
    --allow-open          also the instances whose best known primal and dual bounds differ (default: known optimum,
                          the two bounds agreeing within 1e-6 + 1e-4 |bound|)
    --min-vars N  --max-vars N  --max-cons N      sizes (defaults 2, 200, 500)
    --exclude-ops a,b     operators that CANON's readers do not take (default: gamma,mod,centropy,errorf,signpower)
    no semicontinuous variable, no special ordered set
Selection:
    --per-cell N          instances drawn in each (class, band) (default 3; 0 for all)
    --seed S              seed of the draw (default 2026)
    --bands A,B           upper sizes of the small and medium bands, in variables (default 10,50)
    --classes C1,C2       only these classes
    --names a,b,c         these instances instead of a draw (the filters are not applied); a name that the table
                          does not hold is kept without reference values
    --local-dir DIR       take the files of the instances named from DIR instead of downloading them
    -o FILE               output (default: models.csv beside this script)
    --list                print the counts by class and band of the instances that pass the filters, and exit

Classes, from the kinds of functions that the table counts (the prefix mi- for a model with binary or integer
variables): quadratic (no function beyond quadratic), polynomial (polynomial functions, none signomial or general),
general (signomial or general nonlinear functions).

The reference values are those of the table when it was downloaded: delete it and run with --fetch to refresh it.

Downloads always verify the certificate of the server.  Where Python cannot (CERTIFICATE_VERIFY_FAILED), they are
tried again with the certificate bundles of the system and of the package certifi, then with the certificates of
the intermediate authorities fetched from the address that the server's certificate gives for them, for a server
that does not send them, then with curl or wget.  If none succeeds, the addresses of the files are written to
urls.txt beside the instance files, to be downloaded by other means; a bundle can also be named in the environment
variable SSL_CERT_FILE.
"""
import csv
import math
import os
import random
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://minlplib.org/"
COLUMNS = ["name", "file", "class", "band", "sense", "primal", "dual", "nvars", "ncons", "nbin", "nint", "probtype"]


def parse_args(argv):
    opts = {"instancedata": os.path.join(HERE, "minlplib", "instancedata.csv"), "format": "gms", "dir": None,
            "min-vars": "2", "max-vars": "200", "max-cons": "500",
            "exclude-ops": "gamma,mod,centropy,errorf,signpower", "per-cell": "3", "seed": "2026",
            "bands": "10,50", "classes": None, "names": None, "local-dir": None, "o": os.path.join(HERE, "models.csv")}
    flags = {"fetch": False, "include-convex": False, "allow-open": False, "list": False}
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        key = a[2:] if a.startswith("--") else a[1:] if a.startswith("-") else None
        if key in flags:
            flags[key] = True
        elif key in opts:
            if i + 1 >= len(argv):
                sys.exit("select_models.py: %s needs a value" % a)
            opts[key] = argv[i + 1]
            i += 1
        else:
            sys.exit("select_models.py: unknown argument %s (see --help)" % a)
        i += 1
    return opts, flags


# Where the systems keep the certificates of the authorities they trust
CA_BUNDLES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt",
              "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem")
AGENT = "canon-bench (select_models.py)"
_METHOD = {}                                            # host: the method that verified its certificate


class CertificateError(Exception):
    """The certificate of a server could not be verified by any method; tried: what each one answered."""
    def __init__(self, host, tried):
        Exception.__init__(self, "the certificate of %s cannot be verified" % host)
        self.host, self.tried = host, tried


def _urlopen(url, context=None):
    req = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=120, context=context) as r:
        return r.read()


def _unverified(e):
    """Whether an error of a download is a certificate that could not be verified."""
    return isinstance(e, ssl.SSLCertVerificationError) or isinstance(getattr(e, "reason", None),
                                                                     ssl.SSLCertVerificationError)


def _bundles_context():
    """A verifying context with the bundles of the system and of certifi added to the defaults of Python, for a
    Python that does not look where the system keeps them; None if there is none to add."""
    ctx, found = ssl.create_default_context(), []
    for f in CA_BUNDLES:
        if os.path.isfile(f):
            try:
                ctx.load_verify_locations(cafile=f)
                found.append(f)
            except (ssl.SSLError, OSError):
                pass
    try:
        import certifi
        ctx.load_verify_locations(cafile=certifi.where())
        found.append("certifi")
    except Exception:
        pass
    return (ctx, found) if found else (None, found)


def _ca_issuers(der):
    """The address that a certificate (DER) gives for the certificate of its issuer (Authority Information Access,
    access method caIssuers, 1.3.6.1.5.5.7.48.2), or None."""
    oid = bytes.fromhex("06082b06010505073002")
    i = der.find(oid)
    while i >= 0:
        j = i + len(oid)
        if j + 2 < len(der) and der[j] == 0x86:         # a uniformResourceIdentifier follows: tag, length, text
            n, j = der[j + 1], j + 2
            if n == 0x81:                               # length on one more byte
                n, j = der[j], j + 1
            elif n > 0x81:
                n = 0
            url = der[j:j + n].decode("ascii", "replace")
            if url.startswith("http://"):
                return url
        i = der.find(oid, i + 1)
    return None


def _intermediates(host, port):
    """The certificates (PEM) of the intermediate authorities above the certificate of a server, fetched from the
    addresses that the certificates give, for a server that does not send them -- as a browser does.  They are for
    building the chain only: a certificate that is not an authority's, or that is self-signed (a root: trusted from
    the store of the system only), is not taken."""
    pem = ssl.get_server_certificate((host, port), timeout=30)   # reads the certificate; nothing is trusted yet
    url, seen, out = _ca_issuers(ssl.PEM_cert_to_DER_cert(pem)), set(), []
    while url and url.startswith("http://") and url not in seen and len(out) < 4:
        seen.add(url)
        data = _urlopen(url)
        cert = data.decode("ascii") if data.lstrip().startswith(b"-----BEGIN") else ssl.DER_cert_to_PEM_cert(data)
        probe = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)          # an empty store, to read the certificate with
        probe.load_verify_locations(cadata=cert)
        info = probe.get_ca_certs()                              # the authorities' certificates only
        if len(info) != 1 or info[0].get("subject") == info[0].get("issuer"):
            break
        out.append(cert)
        url = (info[0].get("caIssuers") or (None,))[0]
    return out


def _intermediates_context(host, port, base):
    """A verifying context with the intermediate certificates that the server does not send, or None.  The chain
    must still end at a root of the store: partial chains are not accepted, so that a certificate fetched here is
    never trusted by itself."""
    certs = _intermediates(host, port)
    if not certs:
        return None
    ctx = base or ssl.create_default_context()
    ctx.verify_flags &= ~getattr(ssl, "VERIFY_X509_PARTIAL_CHAIN", 0)
    ctx.load_verify_locations(cadata="".join(certs))
    return ctx


def _external(exe, url):
    """Download with curl or wget, which verify the certificate with the store of the system."""
    args = {"curl": ["-fsSL", "--max-time", "300", "-A", AGENT, "-o", "-"],
            "wget": ["-nv", "-T", "120", "-U", AGENT, "-O", "-"]}[os.path.basename(exe)]
    p = subprocess.run([exe] + args + [url], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        said = (p.stderr.decode("utf-8", "replace").strip().splitlines() or [""])[0]
        raise OSError("exit code %d  %s" % (p.returncode, said[:200]))
    return p.stdout


def fetch(url):
    """The content at an address.  The certificate of the server is always verified: by Python, else with the
    bundles of the system and of certifi, else with the intermediate certificates that the server does not send,
    else by curl or wget.  Raises CertificateError when none can, and the error of the download otherwise."""
    parts = urllib.parse.urlsplit(url)
    host, port = parts.hostname, parts.port or 443
    if host in _METHOD:
        return _METHOD[host](url)
    tried = []

    def attempt(name, get):
        try:
            data = get(url)
        except Exception as e:
            if name in ("by curl", "by wget") or _unverified(e):
                tried.append((name, str(getattr(e, "reason", e))))
                return None
            raise
        _METHOD[host] = get
        if tried:
            print("  the certificate of %s is verified %s" % (host, name))
        return data

    data = attempt("by Python", _urlopen)
    if data is not None or parts.scheme != "https":
        return data
    base, found = _bundles_context()
    if base is not None:
        data = attempt("with the certificate bundles of the system (%s)" % ", ".join(found),
                       lambda u: _urlopen(u, base))
        if data is not None:
            return data
    else:
        tried.append(("certificate bundles of the system", "none found"))
    try:
        ctx = _intermediates_context(host, port, base)
    except Exception as e:
        ctx = None
        tried.append(("intermediate certificates", "cannot be fetched: %s" % e))
    else:
        if ctx is None:
            tried.append(("intermediate certificates", "the certificate of the server names none to fetch"))
    if ctx is not None:
        data = attempt("with the intermediate certificates that the server does not send",
                       lambda u: _urlopen(u, ctx))
        if data is not None:
            return data
    for exe in ("curl", "wget"):
        path = shutil.which(exe)
        if path:
            data = attempt("by " + exe, lambda u, path=path: _external(path, u))
            if data is not None:
                return data
    raise CertificateError(host, tried)


def download(url, path):
    data = fetch(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as f:
        f.write(data)
    os.replace(path + ".part", path)


def certificate_help(e, urls, moddir):
    """What to do when no method verifies the certificate of the server: what was tried, and the other ways."""
    paths = ssl.get_default_verify_paths()
    lines = ["select_models.py: %s; nothing was downloaded without verification." % e, "  Tried:"]
    lines += ["    %s: %s" % t for t in e.tried]
    lines += ["  Python looks for the certificates of the authorities in %s and %s."
              % (paths.cafile or paths.openssl_cafile, paths.capath or paths.openssl_capath),
              "  Either name a bundle that holds the authority of the server (or of the proxy that inspects the",
              "  connection) in the environment variable SSL_CERT_FILE and run again,"]
    if urls:
        listing = os.path.join(moddir, "urls.txt")
        os.makedirs(moddir, exist_ok=True)
        with open(listing, "w") as f:
            f.write("\n".join(urls) + "\n")
        lines += ["  or download the %d files listed in %s into %s by other means" % (len(urls), listing, moddir),
                  "  (a browser, another machine), then run again without --fetch."]
    else:
        lines += ["  or download the file by other means (a browser)."]
    return "\n".join(lines)


def num(text):
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def integer(row, key):
    v = num(row.get(key))
    return int(v) if v is not None else 0


def true(row, key):
    return str(row.get(key, "")).strip().lower() == "true"


def load_table(path):
    """The instances of the table, by name.  The delimiter is a semicolon; a comma is accepted too."""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        head = f.readline()
        f.seek(0)
        delim = ";" if head.count(";") >= head.count(",") else ","
        rows = list(csv.DictReader(f, delimiter=delim))
    if not rows or "name" not in rows[0]:
        sys.exit("select_models.py: %s does not look like the instance table of MINLPLib (no column `name`)" % path)
    need = ["nvars", "ncons", "nbinvars", "nintvars", "primalbound", "dualbound", "objsense", "convex", "formats"]
    missing = [c for c in need if c not in rows[0]]
    if missing:
        sys.exit("select_models.py: %s has no column %s: the layout of the table has changed, see classify() and "
                 "passes() here" % (path, ", ".join(missing)))
    return {r["name"]: r for r in rows}


def classify(row):
    """Class of an instance from the kinds of functions that the table counts."""
    discrete = integer(row, "nbinvars") + integer(row, "nintvars") > 0
    if integer(row, "ngennlfunc") or integer(row, "nsignomfunc"):
        kind = "general"
    elif integer(row, "npolynomfunc"):
        kind = "polynomial"
    elif integer(row, "nquadfunc"):
        kind = "quadratic"
    else:
        kind = "linear"
    return ("mi-" if discrete else "") + kind


def known_optimum(row):
    p, d = num(row.get("primalbound")), num(row.get("dualbound"))
    return p is not None and d is not None and abs(p - d) <= 1e-6 + 1e-4 * max(abs(p), abs(d))


def passes(row, opts, flags, why=None):
    """Whether an instance passes the filters; the reason it does not is counted in why."""
    def no(reason):
        if why is not None:
            why[reason] = why.get(reason, 0) + 1
        return False
    if "'%s'" % opts["format"] not in row.get("formats", ""):
        return no("no file in format " + opts["format"])
    if classify(row).endswith("linear"):
        return no("linear")
    if not flags["include-convex"] and not str(row.get("convex", "")).strip().lower() == "false":
        return no("convex, or convexity unknown")
    n, m = integer(row, "nvars"), integer(row, "ncons")
    if n < int(opts["min-vars"]) or n > int(opts["max-vars"]):
        return no("number of variables")
    if m > int(opts["max-cons"]):
        return no("number of constraints")
    if integer(row, "nsemi") or integer(row, "nsos1") or integer(row, "nsos2"):
        return no("semicontinuous variables or special ordered sets")
    for op in opts["exclude-ops"].split(","):
        if op and true(row, "op" + op.strip()):
            return no("operator " + op.strip())
    if num(row.get("primalbound")) is None:
        return no("no known solution")
    if not flags["allow-open"] and not known_optimum(row):
        return no("optimum not known (primal and dual bounds differ)")
    return True


def band(row, limits):
    n = integer(row, "nvars")
    return "small" if n <= limits[0] else "medium" if n <= limits[1] else "large"


def main(argv):
    opts, flags = parse_args(argv)
    fmt = opts["format"]
    table_path = opts["instancedata"]
    if not os.path.exists(table_path):
        if not flags["fetch"]:
            sys.exit("select_models.py: %s not found; run with --fetch to download it from %s, or give "
                     "--instancedata" % (table_path, URL))
        print("downloading %sinstancedata.csv" % URL)
        try:
            download(URL + "instancedata.csv", table_path)
        except CertificateError as e:
            sys.exit(certificate_help(e, [], "") + "\n  The table goes to %s" % table_path)
        except Exception as e:
            sys.exit("select_models.py: cannot download %sinstancedata.csv (%s); download it by hand to %s"
                     % (URL, e, table_path))
    table = load_table(table_path)
    limits = [int(v) for v in opts["bands"].split(",")]
    moddir = opts["local-dir"] or opts["dir"] or os.path.join(HERE, "minlplib", fmt)

    if opts["names"]:
        chosen = []
        for name in [n.strip() for n in opts["names"].split(",") if n.strip()]:
            row = table.get(name)
            if row is None:
                print("  %s is not in the table: kept without reference values" % name)
                chosen.append({"name": name})
            else:
                chosen.append(row)
    else:
        why = {}
        keep = [r for r in table.values() if passes(r, opts, flags, why)]
        cells = {}
        for r in keep:
            cells.setdefault((classify(r), band(r, limits)), []).append(r)
        print("%d instances in the table, %d pass the filters" % (len(table), len(keep)))
        for reason, count in sorted(why.items(), key=lambda t: -t[1]):
            print("  %5d  left out: %s" % (count, reason))
        print("  class            small  medium  large")
        for c in sorted({k[0] for k in cells}):
            print("  %-16s %5d  %6d  %5d" % (c, len(cells.get((c, "small"), [])), len(cells.get((c, "medium"), [])),
                                              len(cells.get((c, "large"), []))))
        if flags["list"]:
            return 0
        rng = random.Random(int(opts["seed"]))
        per = int(opts["per-cell"])
        only = set(opts["classes"].split(",")) if opts["classes"] else None
        chosen = []
        for key in sorted(cells):
            if only and key[0] not in only:
                continue
            group = sorted(cells[key], key=lambda r: r["name"])
            chosen += group if per <= 0 or len(group) <= per else rng.sample(group, per)

    # Files, and the list
    out_dir = os.path.dirname(os.path.abspath(opts["o"]))
    os.makedirs(out_dir, exist_ok=True)
    lines, missing, blocked = [], [], None
    for r in sorted(chosen, key=lambda r: r["name"]):
        name = r["name"]
        path = os.path.join(moddir, "%s.%s" % (name, fmt))
        if not os.path.exists(path):
            if flags["fetch"] and not opts["local-dir"] and blocked is None:
                print("downloading %s%s/%s.%s" % (URL, fmt, name, fmt))
                try:
                    download("%s%s/%s.%s" % (URL, fmt, name, fmt), path)
                    time.sleep(0.2)
                except CertificateError as e:           # the same for every file: no point in going on
                    blocked = e
                    missing.append(name)
                except Exception as e:
                    print("  failed: %s" % e)
                    missing.append(name)
            else:
                missing.append(name)
        if "nvars" in r:
            lines.append({"name": name, "file": os.path.relpath(path, out_dir), "class": classify(r),
                          "band": band(r, limits), "sense": str(r.get("objsense", "")).strip(),
                          "primal": r.get("primalbound", ""), "dual": r.get("dualbound", ""),
                          "nvars": integer(r, "nvars"), "ncons": integer(r, "ncons"), "nbin": integer(r, "nbinvars"),
                          "nint": integer(r, "nintvars"), "probtype": r.get("probtype", "")})
        else:
            lines.append({"name": name, "file": os.path.relpath(path, out_dir), "class": "local", "band": ""})
    with open(opts["o"], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for line in lines:
            w.writerow(line)
    print("%d models written to %s" % (len(lines), opts["o"]))
    if blocked is not None:
        print(certificate_help(blocked, ["%s%s/%s.%s" % (URL, fmt, n, fmt) for n in missing], moddir))
        return 1
    if missing:
        print("files missing in %s (run with --fetch, or put them there): %s" % (moddir, " ".join(missing)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
