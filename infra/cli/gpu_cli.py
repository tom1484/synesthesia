"""gpu: manage Vast.ai GPU instances, code sync, images and GCS for this project.

Run `gpu -h` or `gpu <command> -h`. See infra/README.md for the workflow.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import contextlib
import fcntl
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

import sync

INFRA = Path(__file__).resolve().parent.parent  # <repo>/infra
ROOT = INFRA.parent                              # <repo>
STATE = ROOT / ".mlinfra"
REGISTRY = STATE / "instances.json"
SSH_DIR = Path.home() / ".ssh"
SSH_CONF = SSH_DIR / "config.d" / "mlinfra.conf"
KNOWN_HOSTS = SSH_DIR / "mlinfra_known_hosts"
IMAGE_FILE = INFRA / "docker" / "IMAGE"
REMOTE_PROJECT = "/workspace/project"
REMOTE_PY = 'P=$(command -v python3 || echo /opt/conda/envs/rl/bin/python); exec "$P"'

DEFAULTS = {
    "project": ROOT.name,
    "image": {"repository": None, "ref": None},
    "gcs": {"bucket": None, "project": None, "prefix": None, "location": "US", "key_file": None,
            "service_account": "mlinfra-instances"},
    "isaacgym": {"archive": None, "sha256": None, "gcs_uri": None},
    "vast": {"ssh_key": "~/.ssh/vast_ed25519", "disk_gb": 60, "max_price": 0.60,
             "gpus": ["RTX_4060", "RTX_4060_Ti", "RTX_3060", "RTX_3070", "RTX_4070"],
             "min_reliability": 0.98, "min_cuda": 12.1, "min_inet_down": 200,
             "verified": True},
    "sky": {"enabled": False, "accelerators": "RTX3060:1", "disk_gb": 60},
    "wandb": {"key_file": None, "entity": None, "project": None},
    "sync": {"max_file_mb": 20},
    "limits": {"max_instances": 2},
}


# --------------------------------------------------------------------------- utils

def die(msg: str, code: int = 1):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def info(msg: str):
    print(msg, file=sys.stderr)


def run(cmd, check=True, capture=False, input=None, env=None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, text=True, capture_output=capture, input=input, env=env)
    if check and r.returncode != 0:
        detail = (r.stderr or r.stdout or "").strip() if capture else ""
        die(f"command failed ({r.returncode}): {shlex.join(cmd)}" + (f"\n{detail}" if detail else ""))
    return r


def confirm(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        die(f"{prompt} -- needs confirmation; re-run with --yes")
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config() -> dict:
    cfg_file = INFRA / "config.yaml"
    user = yaml.safe_load(cfg_file.read_text()) if cfg_file.exists() else {}
    cfg = deep_merge(DEFAULTS, user or {})
    cfg["gcs"]["prefix"] = cfg["gcs"]["prefix"] or cfg["project"]
    return cfg


def expand(p: str | None) -> Path | None:
    return Path(os.path.expanduser(p)) if p else None


def image_ref(cfg) -> str:
    ref = cfg["image"]["ref"] or (IMAGE_FILE.read_text().strip() if IMAGE_FILE.exists() else "")
    if not ref:
        die("no image configured. Build and push one with `gpu image build --push`, "
            "or set image.ref in infra/config.yaml")
    return ref


def gcs_prefix(cfg) -> str | None:
    b = cfg["gcs"]["bucket"]
    return f"gs://{b}/{cfg['gcs']['prefix']}" if b else None


def isaacgym_uri(cfg) -> str | None:
    if cfg["isaacgym"]["gcs_uri"]:
        return cfg["isaacgym"]["gcs_uri"]
    b = cfg["gcs"]["bucket"]
    return f"gs://{b}/shared/isaacgym/IsaacGym_Preview_4_Package.tar.gz" if b else None


# ------------------------------------------------------------------------ registry

def load_registry() -> dict:
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}


def save_registry(reg: dict):
    STATE.mkdir(exist_ok=True)
    tmp = REGISTRY.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(reg, indent=2, sort_keys=True))
    tmp.replace(REGISTRY)
    write_ssh_config(reg)


@contextlib.contextmanager
def registry_lock():
    """Serialize registry read-modify-write between concurrent `gpu` processes."""
    STATE.mkdir(exist_ok=True)
    with open(STATE / "instances.lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def put_inst(alias: str, entry):
    """Set (or, with None, remove) one registry entry, re-reading the file under a lock, so a
    long-running command (e.g. two `gpu launch` at once) never drops another's entry."""
    with registry_lock():
        reg = load_registry()
        if entry is None:
            reg.pop(alias, None)
        else:
            reg[alias] = entry
        save_registry(reg)
        return reg


def get_inst(alias: str) -> dict:
    reg = load_registry()
    if alias not in reg:
        die(f"unknown instance '{alias}'. Known: {', '.join(reg) or '(none)'}")
    return reg[alias]


def host(alias: str) -> str:
    return f"gpu-{alias}"


def sync_state_file(alias: str) -> Path:
    return STATE / "sync" / f"{alias}.json"


# ----------------------------------------------------------------------------- ssh

def write_ssh_config(reg: dict):
    SSH_CONF.parent.mkdir(parents=True, exist_ok=True)
    KNOWN_HOSTS.mkdir(parents=True, exist_ok=True)
    blocks = ["# Generated by infra/cli/gpu_cli.py -- edits are overwritten.\n"]
    for alias, inst in sorted(reg.items()):
        ssh = inst.get("ssh")
        if not ssh:
            continue
        lines = [f"Host {host(alias)}",
                 f"  HostName {ssh['host']}",
                 f"  Port {ssh['port']}",
                 f"  User {ssh.get('user', 'root')}",
                 f"  IdentityFile {ssh['identity']}",
                 "  IdentitiesOnly yes",
                 # Vast reuses host:port pairs across instances, so pin host keys
                 # per alias (trust on first use) instead of the global known_hosts.
                 "  StrictHostKeyChecking accept-new",
                 f"  UserKnownHostsFile {KNOWN_HOSTS / alias}",
                 "  ServerAliveInterval 30",
                 "  ServerAliveCountMax 6",
                 "  ControlMaster auto",
                 f"  ControlPath {KNOWN_HOSTS}/cm-%C",
                 "  ControlPersist 60"]
        blocks.append("\n".join(lines) + "\n")
    SSH_CONF.write_text("\n".join(blocks))
    main_conf = SSH_DIR / "config"
    include = f"Include {SSH_CONF}"
    text = main_conf.read_text() if main_conf.exists() else ""
    if include not in text:
        # Include must precede Host blocks to apply globally.
        main_conf.write_text(f"{include}\n{text}")
        main_conf.chmod(0o600)
        info(f"added '{include}' to {main_conf}")


def reset_known_host(alias: str):
    (KNOWN_HOSTS / alias).unlink(missing_ok=True)


def ssh_cmd(alias: str, script: str, tty=False) -> list[str]:
    opts = ["-t"] if tty else ["-o", "BatchMode=yes"]
    return ["ssh", *opts, "-o", "ConnectTimeout=20", host(alias), script]


def rexec(alias: str, script: str, check=True, capture=False, tty=False, input=None):
    """Run a bash script on the instance in a login shell (mlinfra profile loaded)."""
    return run(ssh_cmd(alias, "bash -lc " + shlex.quote(script), tty=tty),
               check=check, capture=capture, input=input)


def reachable(alias: str) -> bool:
    r = subprocess.run(ssh_cmd(alias, "true"), capture_output=True, text=True)
    return r.returncode == 0


def wait_ssh(alias: str, timeout: int = 600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if reachable(alias):
            return
        time.sleep(10)
    die(f"ssh to {host(alias)} not ready after {timeout}s")


# ---------------------------------------------------------------------------- vast

def vast(*args, capture=True, check=True):
    return run(["vastai", *args, "--raw"], capture=capture, check=check)


def vast_json(*args):
    out = vast(*args).stdout
    return json.loads(out[out.find(next(c for c in out if c in "[{")):])


def vast_instance(iid: int) -> dict | None:
    r = vast("show", "instance", str(iid), check=False)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    try:
        d = json.loads(r.stdout)
    except json.JSONDecodeError:
        return None
    # A destroyed instance comes back as {"instances": null}.
    if isinstance(d, dict) and "instances" in d:
        d = d["instances"]
    return d or None


def vast_ssh_endpoint(inst: dict) -> tuple[str, int]:
    ports = (inst.get("ports") or {}).get("22/tcp")
    if inst.get("public_ipaddr") and ports:
        return inst["public_ipaddr"].strip(), int(ports[0]["HostPort"])
    return inst["ssh_host"], int(inst["ssh_port"])


def offer_query(cfg, gpus: list[str], num_gpus: int, max_price: float, disk: int) -> str:
    v = cfg["vast"]
    q = [f"gpu_name in [{','.join(gpus)}]" if len(gpus) > 1 else f"gpu_name={gpus[0]}",
         f"num_gpus={num_gpus}", "rentable=true", f"reliability>{v['min_reliability']}",
         f"cuda_max_good>={v['min_cuda']}", f"disk_space>={disk}", f"dph_total<={max_price}",
         f"inet_down>={v['min_inet_down']}", "direct_port_count>=1"]
    if v["verified"]:
        q.append("verified=true")
    return " ".join(q)


def cpu_model(o: dict) -> str:
    """The offer's CPU model, shortened. Isaac Gym training speed depends on it (infra/GUIDE.md)."""
    name = str(o.get("cpu_name") or "?")
    for noise in ("®", "™", "(R)", "(TM)", " Processor", " CPU", "AMD ", "Intel ", "Core "):
        name = name.replace(noise, "")
    return re.sub(r"\s+", " ", name).strip()[:24]


def print_offers(offers: list[dict]):
    print(f"{'OFFER':>10}  {'GPU':<14} {'N':>1} {'VRAM':>5} {'$/HR':>6} {'REL':>5} {'CUDA':>5} "
          f"{'DRIVER':<11} {'DOWN':>5} {'DISK':>5} {'CPU':>4} {'RAM':>4}  {'CPU MODEL':<24}  LOCATION")
    for o in offers:
        print(f"{o['id']:>10}  {o['gpu_name']:<14} {o['num_gpus']:>1} {round(o['gpu_ram'] / 1024):>4}G "
              f"{o['dph_total']:>6.3f} {o.get('reliability2', 0):>5.3f} {o['cuda_max_good']:>5} "
              f"{str(o.get('driver_version', '')):<11} {int(o['inet_down']):>5} {int(o['disk_space']):>5} "
              f"{o.get('cpu_cores_effective', 0):>4.0f} {round(o['cpu_ram'] / 1024):>4}  {cpu_model(o):<24}  "
              f"{o.get('geolocation', '')}")


# ---------------------------------------------------------------------------- sky

def sky_cluster(alias: str) -> str:
    return f"mlinfra-{alias}"


def sky_ssh_endpoint(alias: str) -> dict:
    """Read the ssh settings SkyPilot generated for the cluster."""
    f = Path.home() / ".sky" / "generated" / "ssh" / sky_cluster(alias)
    if not f.exists():
        die(f"SkyPilot ssh config not found at {f}")
    opts = {}
    for line in f.read_text().splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and not parts[0].lower() == "host":
            opts[parts[0].lower()] = parts[1]
    if "proxycommand" in opts:
        die("SkyPilot cluster uses a ProxyCommand; not supported by gpu ssh config yet")
    return {"host": opts["hostname"], "port": int(opts.get("port", 22)),
            "user": opts.get("user", "root"), "identity": opts["identityfile"]}


# ----------------------------------------------------------------------- manifests

def local_manifest(patterns) -> dict:
    import manifest
    return manifest.build(str(ROOT), patterns)


def remote_manifest(alias: str, patterns) -> dict:
    src = (INFRA / "cli" / "manifest.py").read_text()
    args = " ".join(shlex.quote(a) for a in [REMOTE_PROJECT, *patterns])
    r = run(ssh_cmd(alias, f"{REMOTE_PY} - {args}"), capture=True, input=src)
    out = r.stdout
    return json.loads(out[out.index("{"):])


def git_info() -> dict:
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True)
    return {"local_commit": head.stdout.strip() or None,
            "local_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None}


# --------------------------------------------------------------------- remote init

def instance_env(cfg, alias: str, inst: dict) -> str:
    env = {"MLINFRA_ALIAS": alias, "MLINFRA_PROJECT": cfg["project"],
           "MLINFRA_IMAGE": inst.get("image", ""), "MLINFRA_BACKEND": inst["backend"]}
    if gcs_prefix(cfg):
        env["MLINFRA_GCS_PREFIX"] = gcs_prefix(cfg)
        env["MLINFRA_ISAACGYM_URI"] = isaacgym_uri(cfg)
    if cfg["isaacgym"]["sha256"]:
        env["MLINFRA_ISAACGYM_SHA256"] = cfg["isaacgym"]["sha256"]
    # W&B defaults for every run on the instance; wandb.init arguments override them.
    env["WANDB_PROJECT"] = cfg["wandb"]["project"] or cfg["project"]
    if cfg["wandb"]["entity"]:
        env["WANDB_ENTITY"] = cfg["wandb"]["entity"]
    return "".join(f"{k}={shlex.quote(str(v))}\n" for k, v in env.items())


def remote_init(cfg, alias: str):
    inst = get_inst(alias)
    h = host(alias)
    info(f"[{alias}] refreshing remote tools in /opt/mlinfra")
    run(["rsync", "-a", "--delete", f"{INFRA / 'remote'}/", f"{h}:/opt/mlinfra/"])
    # chmod/chown here rather than rsync flags: macOS's openrsync ignores --chmod.
    rexec(alias, "chown -R root:root /opt/mlinfra && chmod 755 /opt/mlinfra/bin/* && mkdir -p /workspace/runtime/secrets /workspace/runtime/isaacgym "
                 "/workspace/runtime/sync && chmod 700 /workspace/runtime/secrets")
    rexec(alias, "cat > /workspace/runtime/instance.env", input=instance_env(cfg, alias, inst))

    key = expand(cfg["gcs"]["key_file"])
    if key and key.exists():
        info(f"[{alias}] installing GCS service-account key")
        run(["scp", "-q", str(key), f"{h}:/workspace/runtime/secrets/gcs-sa.json"])
        rexec(alias, "chmod 600 /workspace/runtime/secrets/gcs-sa.json")
    elif cfg["gcs"]["bucket"]:
        info(f"[{alias}] warning: gcs.bucket is set but gcs.key_file is missing; GCS will not work on the instance")
    wkey = expand(cfg["wandb"]["key_file"])
    if wkey and wkey.exists():
        info(f"[{alias}] installing W&B API key")
        run(["scp", "-q", str(wkey), f"{h}:/workspace/runtime/secrets/wandb-key"])
        rexec(alias, "chmod 600 /workspace/runtime/secrets/wandb-key")
    elif wkey:
        info(f"[{alias}] warning: wandb.key_file ({wkey}) does not exist; W&B logging stays off on the instance")

    has_gym = rexec(alias, "python -c 'import isaacgym'", check=False, capture=True).returncode == 0
    has_gcs = bool(gcs_prefix(cfg) and key and key.exists())
    archive = expand(cfg["isaacgym"]["archive"])
    if not has_gym and not has_gcs:
        if not archive or not archive.exists():
            info(f"[{alias}] warning: Isaac Gym not installed and no archive configured (isaacgym.archive)")
        else:
            info(f"[{alias}] uploading Isaac Gym archive ({archive.stat().st_size >> 20} MB)")
            run(["rsync", "-a", "--partial", str(archive),
                 f"{h}:/workspace/runtime/isaacgym/IsaacGym_Preview_4_Package.tar.gz"])
    info(f"[{alias}] running ws-init")
    rexec(alias, "/opt/mlinfra/bin/ws-init")
    # ws-init only logs these failures, so `launch` would otherwise end with "ready"
    if has_gcs:
        r = rexec(alias, f"gcloud storage ls {gcs_prefix(cfg)}/ >/dev/null", check=False, capture=True)
        if r.returncode:
            blocked = "not available in your location" in (r.stderr or "")
            info(f"[{alias}] WARNING: GCS is unreachable from the instance"
                 + ("; Google blocks this host's location, so destroy it and rent elsewhere" if blocked else ""))
    if rexec(alias, "python -c 'import isaacgym'", check=False, capture=True).returncode:
        info(f"[{alias}] WARNING: Isaac Gym is not installed; see the ws-init lines above")


# ------------------------------------------------------------------------ commands

def cmd_list(cfg, a):
    gpus = a.gpu.split(",") if a.gpu else cfg["vast"]["gpus"]
    disk = a.disk or cfg["vast"]["disk_gb"]
    q = offer_query(cfg, gpus, a.num_gpus, a.max_price or cfg["vast"]["max_price"], disk)
    offers = vast_json("search", "offers", q, "--storage", str(disk), "-o", "dph_total")
    print_offers(offers[: a.limit])
    info(f"\n{len(offers)} offers match: {q}\nLaunch a specific one with: gpu launch <alias> --offer <OFFER>")


def cmd_launch(cfg, a):
    alias = a.alias
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,30}", alias):
        die("alias must be lowercase letters, digits and '-'")
    reg = load_registry()
    if alias in reg:
        die(f"'{alias}' already exists ({reg[alias]['backend']} {reg[alias].get('id') or reg[alias].get('cluster')}). "
            "Use `gpu start` or pick another alias.")
    if len(reg) >= cfg["limits"]["max_instances"] and not a.yes:
        die(f"{len(reg)} instances already registered (limits.max_instances={cfg['limits']['max_instances']})")
    image = image_ref(cfg)
    backend = a.backend
    if backend == "sky" and not cfg["sky"]["enabled"]:
        # SkyPilot 0.14.1 rents Vast's first offer by "score" with no price cap. With
        # vastai-sdk 1.x the GPU filter is dropped too (an RTX3090:1 request rented an
        # RTX PRO 6000 at $1.11/hr); with 0.2.5 it fails before renting. See README.
        die("the SkyPilot backend is disabled: on Vast it can rent a different GPU at any price. "
            "Set sky.enabled: true in infra/config.yaml only after re-testing a newer SkyPilot.")
    disk = a.disk or (cfg["sky"]["disk_gb"] if backend == "sky" else cfg["vast"]["disk_gb"])

    if backend == "vast":
        key = expand(cfg["vast"]["ssh_key"])
        if not key or not key.exists():
            die(f"vast.ssh_key {key} not found. Create it with `gpu setup-ssh`.")
        max_price = a.max_price or cfg["vast"]["max_price"]
        if a.offer:
            # `id=` matches nothing in offer search; ask_contract_id is the offer id
            # (the vastai CLI warns that it does not know the field but passes it on).
            found = vast_json("search", "offers", f"ask_contract_id={a.offer}", "--storage", str(disk))
            offers = [o for o in found if o["id"] == a.offer]
            if not offers:
                die(f"offer {a.offer} is not available")
        else:
            gpus = a.gpu.split(",") if a.gpu else cfg["vast"]["gpus"]
            offers = vast_json("search", "offers", offer_query(cfg, gpus, a.num_gpus, max_price, disk),
                               "--storage", str(disk), "-o", "dph_total")
            if not offers:
                die("no offers match; try `gpu list` with different --gpu/--max-price")
        offer = offers[0]
        if offer["dph_total"] > max_price:
            die(f"offer costs ${offer['dph_total']:.3f}/hr, above max_price ${max_price:.2f}/hr")
        print_offers([offer])
        if not confirm(f"Rent offer {offer['id']} as '{alias}' for ${offer['dph_total']:.3f}/hr?", a.yes):
            die("aborted")
        onstart = "bash -lc '/opt/mlinfra/bin/ws-init --boot >> /workspace/runtime/boot.log 2>&1'"
        res = vast_json("create", "instance", str(offer["id"]), "--image", image, "--disk", str(disk),
                        "--ssh", "--direct", "--cancel-unavail", "--label", f"mlinfra:{cfg['project']}:{alias}",
                        "--onstart-cmd", onstart)
        if not res.get("success"):
            die(f"vast create failed: {res}")
        iid = int(res["new_contract"])
        reg[alias] = {"backend": "vast", "id": iid, "offer": offer["id"], "gpu": offer["gpu_name"],
                      "num_gpus": offer["num_gpus"], "price": offer["dph_total"], "image": image,
                      "created_at": now_iso(), "project": cfg["project"]}
        put_inst(alias, reg[alias])
        info(f"[{alias}] created Vast instance {iid}; waiting for it to start (image pull can take several minutes)")
        t0 = time.time()
        while True:
            inst = vast_instance(iid)
            status = (inst or {}).get("actual_status")
            if status == "running" and (inst.get("ssh_host") or inst.get("public_ipaddr")):
                break
            if time.time() - t0 > a.timeout:
                die(f"instance {iid} not running after {a.timeout}s (status={status}, "
                    f"msg={(inst or {}).get('status_msg')}). It is still registered; check `gpu status`.")
            info(f"  status={status or 'pending'} {((inst or {}).get('status_msg') or '')[:80]}")
            time.sleep(15)
        h, p = vast_ssh_endpoint(inst)
        reg[alias]["ssh"] = {"host": h, "port": p, "user": "root", "identity": str(key)}
        put_inst(alias, reg[alias])
    else:
        task = STATE / "sky" / f"{alias}.yaml"
        task.parent.mkdir(parents=True, exist_ok=True)
        accel = a.gpu or cfg["sky"]["accelerators"]
        # No workdir/file_mounts: code moves only via explicit gpu sync-up/down.
        task.write_text(yaml.safe_dump({
            "name": alias,
            "resources": {"cloud": "vast", "accelerators": accel, "disk_size": disk,
                          "image_id": f"docker:{image}"},
        }, sort_keys=False))
        if not confirm(f"Launch SkyPilot cluster {sky_cluster(alias)} ({accel}) on Vast?", a.yes):
            die("aborted")
        reg[alias] = {"backend": "sky", "cluster": sky_cluster(alias), "gpu": accel, "image": image,
                      "created_at": now_iso(), "project": cfg["project"]}
        put_inst(alias, reg[alias])
        if run(["sky", "launch", "-y", "-c", sky_cluster(alias), str(task)], check=False).returncode:
            if live_status(alias, reg[alias])["status"] == "gone?":
                put_inst(alias, None)
                die(f"sky launch failed and left no cluster; '{alias}' was not registered")
            die(f"sky launch failed; cluster {sky_cluster(alias)} exists and stays registered. "
                f"Inspect with `sky status`, remove with `gpu destroy {alias}`.")
        reg[alias]["ssh"] = sky_ssh_endpoint(alias)
        put_inst(alias, reg[alias])

    reset_known_host(alias)
    sync_state_file(alias).unlink(missing_ok=True)
    info(f"[{alias}] waiting for ssh")
    wait_ssh(alias)
    remote_init(cfg, alias)
    empty = rexec(alias, f"[ -z \"$(ls -A {REMOTE_PROJECT} 2>/dev/null)\" ]", check=False).returncode == 0
    if empty:
        info(f"[{alias}] remote project is empty; doing initial sync-up")
        do_sync(cfg, alias, "up", dry_run=False, force=False, delete=False, only=None)
    info(f"\n[{alias}] ready.  gpu ssh {alias}   |   gpu code {alias}")


def cmd_init(cfg, a):
    remote_init(cfg, a.alias)


def live_status(alias: str, inst: dict) -> dict:
    if inst["backend"] == "vast":
        v = vast_instance(inst["id"])
        if not v:
            return {"status": "gone?"}
        return {"status": v.get("actual_status") or v.get("cur_state") or "?",
                "price": v.get("dph_total"), "gpu": v.get("gpu_name")}
    r = run(["sky", "status", sky_cluster(alias)], capture=True, check=False)
    m = re.search(rf"^{re.escape(sky_cluster(alias))}\s.*?\b(UP|STOPPED|INIT)\b", r.stdout, re.M)
    return {"status": m.group(1).lower() if m else "gone?"}


def cmd_status(cfg, a):
    reg = load_registry()
    print(f"{'ALIAS':<10} {'BACKEND':<7} {'ID':<22} {'STATUS':<10} {'GPU':<14} {'$/HR':>6}  SSH")
    for alias, inst in sorted(reg.items()):
        s = live_status(alias, inst)
        ident = str(inst.get("id") or inst.get("cluster"))
        price = s.get("price") or inst.get("price")
        print(f"{alias:<10} {inst['backend']:<7} {ident:<22} {s['status']:<10} {str(s.get('gpu') or inst.get('gpu')):<14} "
              f"{(f'{price:.3f}' if price else '-'):>6}  {host(alias)}")
    if not reg:
        info("no instances. Launch one with `gpu launch <alias>`.")
    # Vast instances carrying our label but missing from the registry
    known = {i.get("id") for i in reg.values()}
    try:
        others = [v for v in vast_json("show", "instances")
                  if str(v.get("label", "")).startswith("mlinfra:") and v["id"] not in known]
    except Exception:
        others = []
    for v in others:
        info(f"warning: Vast instance {v['id']} ({v.get('label')}, {v.get('actual_status')}) is not in this "
             f"machine's registry. In a Vast team it may be a teammate's; otherwise manage it with `vastai` "
             f"or destroy it to stop charges")


def cmd_ssh(cfg, a):
    get_inst(a.alias)
    cmd = ["ssh", host(a.alias)]
    if a.command:
        # Like ssh: arguments are joined with spaces and parsed by the remote shell,
        # so `gpu ssh dev 'cd x && ls'` works.
        cmd = ["ssh", *(["-t"] if sys.stdin.isatty() else []), host(a.alias),
               "bash -lc " + shlex.quote(" ".join(a.command))]
    os.execvp("ssh", cmd)


def cmd_code(cfg, a):
    get_inst(a.alias)
    run(["code", "--folder-uri", f"vscode-remote://ssh-remote+{host(a.alias)}{a.path}"])


def cmd_tunnel(cfg, a):
    get_inst(a.alias)
    local, _, remote = a.ports.partition(":")
    remote = remote or local
    info(f"forwarding localhost:{local} -> {a.alias}:{remote} (Ctrl-C to stop)")
    os.execvp("ssh", ["ssh", "-N", "-L", f"{local}:localhost:{remote}", host(a.alias)])


def print_plan(p: sync.Plan, direction: str, alias: str, delete: bool, limit: int = 30):
    src, dst = ("local", alias) if direction == "up" else (alias, "local")
    def show(title, items):
        if items:
            print(f"{title} ({len(items)}):")
            for x in items[:limit]:
                print(f"    {x}")
            if len(items) > limit:
                print(f"    ... {len(items) - limit} more")
    show(f"  copy {src} -> {dst}", p.copy)
    show(f"  delete on {dst}" + ("" if delete else " (skipped; pass --delete)"), p.delete)
    show(f"  CONFLICTS: changed on both sides since last sync", p.conflicts)
    show(f"  changed only on {dst} (kept; run sync-{'down' if direction == 'up' else 'up'} to bring them over)",
         p.dst_only_changes)
    if p.empty and not p.dst_only_changes:
        print(f"  in sync ({p.unchanged} files)")


def do_sync(cfg, alias: str, direction: str, dry_run: bool, force: bool, delete: bool, only):
    get_inst(alias)
    patterns = sync.load_patterns(ROOT)
    state_file = sync_state_file(alias)
    base = json.loads(state_file.read_text())["base"] if state_file.exists() else {}
    loc = local_manifest(patterns)
    rem = remote_manifest(alias, patterns)
    src, dst = (loc, rem) if direction == "up" else (rem, loc)
    p = sync.plan(src, dst, base)
    if only:
        keep = lambda xs: [x for x in xs if any(x == o or x.startswith(o.rstrip("/") + "/") for o in only)]
        p.copy, p.delete, p.conflicts = keep(p.copy), keep(p.delete), keep(p.conflicts)
    print_plan(p, direction, alias, delete)
    if dry_run:
        return
    if p.conflicts and not force:
        die("refusing to overwrite conflicting files. Inspect with `gpu diff "
            f"{alias} <path>`, then resolve by editing one side, or re-run with --force "
            f"to let the {'local' if direction == 'up' else 'remote'} version win "
            "(optionally limited with --only PATH).")
    # --force makes the destination match the source: conflicts and
    # destination-only edits are overwritten too. Removing files that exist only
    # at the destination additionally requires --delete.
    overridden = (p.conflicts + p.dst_only_changes) if force else []
    if overridden:
        info(f"--force: overwriting {len(overridden)} file(s) changed at the destination")
    copy = [x for x in p.copy + overridden if x in src]
    dele = (p.delete + [x for x in overridden if x not in src]) if delete else []
    big = [x for x in copy if direction == "up" and (ROOT / x).is_file() and (ROOT / x).stat().st_size > cfg["sync"]["max_file_mb"] << 20]
    if big:
        info(f"warning: large files in sync (> {cfg['sync']['max_file_mb']} MB): {', '.join(big[:5])}. "
             "Consider adding them to .syncignore and moving them to GCS (data push).")
    h = host(alias)
    if copy:
        with tempfile.NamedTemporaryFile("w", delete=False) as f:
            f.write("\n".join(copy) + "\n")
            listfile = f.name
        try:
            if direction == "up":
                run(["rsync", "-a", f"--files-from={listfile}", f"{ROOT}/", f"{h}:{REMOTE_PROJECT}/"])
            else:
                run(["rsync", "-a", f"--files-from={listfile}", f"{h}:{REMOTE_PROJECT}/", f"{ROOT}/"])
        finally:
            os.unlink(listfile)
    if dele:
        if direction == "up":
            rexec(alias, f"cd {REMOTE_PROJECT} && xargs -0 rm -f --", input="\0".join(dele))
        else:
            for x in dele:
                (ROOT / x).unlink(missing_ok=True)
    dst_after = sync.apply(dst, src, copy, dele)
    base_new = sync.new_base(src, dst_after, base)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    gi = git_info()
    state_file.write_text(json.dumps({"base": base_new, "synced_at": now_iso(), "direction": direction,
                                      "instance": get_inst(alias).get("id") or get_inst(alias).get("cluster"),
                                      **gi}, indent=1, sort_keys=True))
    rexec(alias, "mkdir -p /workspace/runtime/sync && cat > /workspace/runtime/sync/state.json",
          input=json.dumps({"alias": alias, "synced_at": now_iso(), "direction": direction, **gi}, indent=2))
    info(f"sync-{direction}: copied {len(copy)}, deleted {len(dele)}")


def cmd_sync(cfg, a, direction):
    do_sync(cfg, a.alias, direction, a.dry_run, a.force, a.delete, a.only)


def cmd_diff(cfg, a):
    if not a.path:
        info("changes since last sync (sync-up view):")
        do_sync(cfg, a.alias, "up", dry_run=True, force=False, delete=False, only=None)
        return
    get_inst(a.alias)
    r = run(ssh_cmd(a.alias, f"cat {shlex.quote(REMOTE_PROJECT + '/' + a.path)}"), capture=True, check=False)
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=Path(a.path).suffix) as f:
        f.write(r.stdout if r.returncode == 0 else "")
    local = ROOT / a.path
    subprocess.run(["diff", "-u", "--label", f"{a.alias}:{a.path}", "--label", f"local:{a.path}",
                    f.name, str(local) if local.exists() else "/dev/null"])
    os.unlink(f.name)


def cmd_git_push(cfg, a):
    """Send local history to the instance as refs/remotes/local/* (creating the
    remote repo if needed) so remote commits share ancestry with local ones."""
    get_inst(a.alias)
    state = json.loads(sync_state_file(a.alias).read_text()) if sync_state_file(a.alias).exists() else {}
    with tempfile.NamedTemporaryFile(suffix=".bundle", delete=False) as f:
        bundle = f.name
    run(["git", "-C", str(ROOT), "bundle", "create", "-q", bundle, "--branches", "--tags"])
    run(["scp", "-q", bundle, f"{host(a.alias)}:/workspace/runtime/local.bundle"])
    os.unlink(bundle)
    base = state.get("local_commit") or "local/main"
    rexec(a.alias, f"""
cd {REMOTE_PROJECT}
if [ ! -d .git ]; then
  git init -q -b main
  fresh=1
fi
git fetch -q /workspace/runtime/local.bundle '+refs/heads/*:refs/remotes/local/*' '+refs/tags/*:refs/tags/*'
if [ "${{fresh:-0}}" = 1 ]; then
  # Point main at the commit last synced, keeping the working tree as is,
  # so `git status` shows exactly the edits made since that sync.
  git reset -q --mixed {shlex.quote(base)} 2>/dev/null || git reset -q --mixed local/main
  echo "initialized git repo at {REMOTE_PROJECT} on $(git rev-parse --short HEAD)"
fi
git log --oneline -1 local/main | sed 's/^/local\\/main: /'
""")
    remote = f"gpu-{a.alias}"
    url = f"{host(a.alias)}:{REMOTE_PROJECT}"
    existing = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", remote], capture_output=True, text=True)
    if existing.returncode != 0:
        run(["git", "-C", str(ROOT), "remote", "add", remote, url])
    info(f"remote commits can now be fetched locally with: git fetch {remote}  (then merge/cherry-pick {remote}/main)")


def preflight(cfg, alias: str) -> list[str]:
    """Warnings about work that only exists on the instance."""
    warns = []
    if not reachable(alias):
        return [f"cannot reach {alias} over ssh; unable to check for unsynced code or checkpoints"]
    patterns = sync.load_patterns(ROOT)
    state_file = sync_state_file(alias)
    base = json.loads(state_file.read_text())["base"] if state_file.exists() else {}
    rem = remote_manifest(alias, patterns)
    changed = [p for p in set(rem) | set(base) if rem.get(p) != base.get(p)]
    if changed:
        warns.append(f"{len(changed)} source file(s) changed on {alias} since last sync "
                     f"(e.g. {', '.join(sorted(changed)[:3])}); run `gpu sync-down {alias}`")
    r = rexec(alias, r"""
train ls 2>/dev/null | awk '$2 == "running" { print "running: " $1 }' || true
python - <<'PY'
import os, json, glob, calendar, time
for run in sorted(os.listdir('/workspace/checkpoints')) if os.path.isdir('/workspace/checkpoints') else []:
    st = '/workspace/runtime/status/ckpt-%s.json' % run
    last = None
    if os.path.exists(st):
        s = json.load(open(st))
        # Files modified at or before this are in GCS: the cutoff of the last upload
        # (covered_until; older status files only have last_success), or a `ckpt pull`.
        up = 'covered_until' if s.get('covered_until') else 'last_success'
        stamps = [calendar.timegm(time.strptime(s[k], '%Y-%m-%dT%H:%M:%SZ'))
                  for k in (up, 'last_pull') if s.get(k)]
        last = max(stamps) if stamps else None
    files = [f for f in glob.glob('/workspace/checkpoints/%s/**/*' % run, recursive=True)
             if os.path.isfile(f) and not f.endswith(('.tmp', '.part'))]
    newer = [f for f in files if last is None or os.path.getmtime(f) > last]
    if newer:
        print('unuploaded: %s %d' % (run, len(newer)))
PY
""", capture=True, check=False)
    for line in r.stdout.splitlines():
        if line.startswith("running: "):
            warns.append(f"training is running on {alias}: {line[9:]}")
        elif line.startswith("unuploaded: "):
            _, run_id, n = line.split()
            warns.append(f"run {run_id} has {n} checkpoint file(s) not uploaded to GCS; run `ckpt push {run_id}` on the instance")
    return warns


def cmd_lifecycle(cfg, a, action):
    inst = get_inst(a.alias)
    if action in ("stop", "destroy"):
        warns = preflight(cfg, a.alias) if not a.skip_checks else ["checks skipped (--skip-checks)"]
        for w in warns:
            info(f"WARNING: {w}")
        if action == "destroy":
            info(f"Destroying deletes everything on the instance's disk ({a.alias}).")
            if not a.yes:
                if not sys.stdin.isatty():
                    die("destroy needs confirmation; re-run with --yes")
                if input(f"Type the alias '{a.alias}' to confirm destroy: ").strip() != a.alias:
                    die("aborted")
        elif not confirm(f"Stop {a.alias}? (On Vast the GPU may be rented by someone else while stopped; "
                         "`gpu start` can then fail until it frees up.)", a.yes):
            die("aborted")
    if inst["backend"] == "vast":
        verb = {"stop": "stop", "start": "start", "destroy": "destroy"}[action]
        # vastai >= 1.9 prompts before destroying and aborts on a closed stdin
        # while still exiting 0, so confirm (above) and check (below) ourselves.
        run(["vastai", verb, "instance", str(inst["id"]), *(["-y"] if action == "destroy" else [])])
        if action == "destroy":
            t0 = time.time()
            while vast_instance(inst["id"]):
                if time.time() - t0 > 120:
                    die(f"Vast instance {inst['id']} still exists after destroy; it stays registered. "
                        "Check `gpu status` / the Vast console.")
                time.sleep(5)
    else:
        verb = {"stop": "stop", "start": "start", "destroy": "down"}[action]
        run(["sky", verb, "-y", inst["cluster"]])
    reg = load_registry()
    if action == "destroy":
        reg.pop(a.alias, None)
        save_registry(reg)
        reset_known_host(a.alias)
        sf = sync_state_file(a.alias)
        if sf.exists():
            sf.rename(sf.with_suffix(f".destroyed-{int(time.time())}.json"))
        subprocess.run(["git", "-C", str(ROOT), "remote", "remove", f"gpu-{a.alias}"], capture_output=True)
        info(f"[{a.alias}] destroyed")
    elif action == "start":
        info(f"[{a.alias}] starting; waiting for it to run")
        if inst["backend"] == "vast":
            t0 = time.time()
            while (v := vast_instance(inst["id"]) or {}).get("actual_status") != "running":
                if time.time() - t0 > a.timeout:
                    die(f"not running after {a.timeout}s (status={v.get('actual_status')}, msg={v.get('status_msg')})")
                time.sleep(15)
            h, p = vast_ssh_endpoint(v)
            reg[a.alias]["ssh"].update({"host": h, "port": p})
        else:
            reg[a.alias]["ssh"] = sky_ssh_endpoint(a.alias)
        save_registry(reg)
        wait_ssh(a.alias)
        remote_init(cfg, a.alias)
        info(f"[{a.alias}] running")
    else:
        info(f"[{a.alias}] stopped (disk is kept and still billed by Vast)")


# ------------------------------------------------------------------------- image

def image_inputs_hash() -> str:
    h = hashlib.sha256()
    files = [INFRA / "docker" / "Dockerfile", INFRA / "docker" / "Dockerfile.dockerignore"]
    for d in ("docker/locks", "docker/locks-feat", "docker/files", "remote"):
        files += sorted(p for p in (INFRA / d).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    for p in files:
        h.update(str(p.relative_to(INFRA)).encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def cmd_image(cfg, a):
    if a.action == "show":
        print(image_ref(cfg))
        return
    repo = cfg["image"]["repository"]
    if not repo:
        die("set image.repository in infra/config.yaml (e.g. ghcr.io/<user>/<name>)")
    tag = f"py38-cu121-{image_inputs_hash()}"
    ref = f"{repo}:{tag}"
    cmd = ["docker", "buildx", "build", "--platform", "linux/amd64", "-f", str(INFRA / "docker" / "Dockerfile"),
           "--build-arg", f"IMAGE_VERSION={tag}", "-t", ref, "--provenance=false",
           "--push" if a.push else "--load", str(INFRA)]
    if platform.machine() in ("arm64", "aarch64"):
        info("note: building linux/amd64 on an ARM host (emulated); expect it to be slower")
    run(cmd)
    if a.push:
        out = run(["docker", "buildx", "imagetools", "inspect", ref, "--format", "{{json .Manifest}}"], capture=True).stdout
        digest = json.loads(out)["digest"]
        IMAGE_FILE.write_text(f"{ref}@{digest}\n")
        info(f"pushed {ref}@{digest}\nrecorded in {IMAGE_FILE.relative_to(ROOT)} (commit it)")
    else:
        info(f"built {ref} locally (not pushed)")


# ---------------------------------------------------------------------- one-time

def cmd_setup_ssh(cfg, a):
    key = expand(cfg["vast"]["ssh_key"])
    if not key.exists():
        run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", f"mlinfra-vast@{platform.node()}", "-f", str(key)])
    pub = Path(str(key) + ".pub").read_text().strip()
    keys = vast_json("show", "ssh-keys")
    if any(k.get("public_key", "").strip().split()[:2] == pub.split()[:2] for k in keys):
        info(f"{key}.pub is already registered with Vast")
    else:
        run(["vastai", "create", "ssh-key", pub])
        info(f"registered {key}.pub with your Vast account")


def cmd_gcs_setup(cfg, a):
    """Owner: create the bucket and a service account limited to it, write a key for it
    locally, and upload the Isaac Gym archive. Collaborator (--key-only): write a key of
    your own for the owner's service account, after the owner's grants (GUIDE.md,
    Collaborators). Idempotent."""
    g = cfg["gcs"]
    if not g["bucket"]:
        die("set gcs.bucket in infra/config.yaml")
    project = (a.gcp_project or g["project"]
               or run(["gcloud", "config", "get-value", "project"], capture=True).stdout.strip())
    if not project:
        die("set gcs.project in infra/config.yaml, or pass --gcp-project")
    bucket = f"gs://{g['bucket']}"
    sa = f"{g['service_account']}@{project}.iam.gserviceaccount.com"
    key = expand(g["key_file"])
    if not key:
        die("set gcs.key_file in infra/config.yaml (where to store the service-account key locally)")
    if a.key_only:
        # A collaborator may read and write the bucket's objects, not its settings.
        if run(["gcloud", "storage", "ls", bucket], check=False, capture=True).returncode:
            die(f"your gcloud login can't list {bucket}. The owner grants roles/storage.objectUser on the "
                "bucket to your Google account (GUIDE.md, Collaborators).")
    else:
        if run(["gcloud", "storage", "buckets", "describe", bucket, "--project", project], check=False, capture=True).returncode:
            info(f"creating {bucket} in {g['location']}")
            run(["gcloud", "storage", "buckets", "create", bucket, "--project", project, "--location", g["location"],
                 "--uniform-bucket-level-access", "--public-access-prevention"])
        if run(["gcloud", "iam", "service-accounts", "describe", sa, "--project", project], check=False, capture=True).returncode:
            run(["gcloud", "iam", "service-accounts", "create", g["service_account"], "--project", project,
                 "--display-name", "mlinfra Vast instances (bucket-scoped)"])
        # Object read/write on this bucket only; no project-level roles.
        run(["gcloud", "storage", "buckets", "add-iam-policy-binding", bucket,
             f"--member=serviceAccount:{sa}", "--role=roles/storage.objectUser"], capture=True)
    if key.exists():
        info(f"{key} exists (key {sa_key_id(key)}); delete it first to make a new key")
    else:
        key.parent.mkdir(parents=True, exist_ok=True)
        if run(["gcloud", "iam", "service-accounts", "keys", "create", str(key), f"--iam-account={sa}",
                "--project", project], check=False).returncode:
            die(f"could not create a key for {sa}"
                + (". The owner grants roles/iam.serviceAccountKeyAdmin on that service account to your "
                   "Google account (GUIDE.md, Collaborators)." if a.key_only else ""))
        key.chmod(0o600)
        info(f"wrote service-account key {sa_key_id(key)} to {key}")
    if a.key_only:
        info(f"GCS ready: {gcs_prefix(cfg)}. Send the key ID above to the owner, who deletes it to revoke access.")
        return
    archive = expand(cfg["isaacgym"]["archive"])
    uri = isaacgym_uri(cfg)
    if archive and archive.exists() and run(["gcloud", "storage", "ls", uri], check=False, capture=True).returncode:
        info(f"uploading Isaac Gym archive to {uri}")
        run(["gcloud", "storage", "cp", str(archive), uri])
    info(f"GCS ready: {gcs_prefix(cfg)} (service account {sa}). Run `gpu init <alias>` for running instances.")


def sa_key_id(key: Path) -> str:
    """The ID of a service-account key file (not secret; `gcloud iam service-accounts keys list` shows it)."""
    return json.loads(key.read_text()).get("private_key_id", "?")


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(prog="gpu", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    p = sp.add_parser("list", help="search Vast offers")
    p.add_argument("--gpu", help="comma-separated Vast GPU names, e.g. RTX_4060,RTX_3060")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--max-price", type=float)
    p.add_argument("--disk", type=int)
    p.add_argument("--limit", type=int, default=15)

    p = sp.add_parser("launch", help="rent a GPU and initialize it")
    p.add_argument("alias")
    p.add_argument("--backend", choices=["vast", "sky"], default="vast")
    p.add_argument("--gpu", help="vast: GPU names (comma-separated); sky: accelerators, e.g. RTX3060:1")
    p.add_argument("--offer", type=int, help="vast: rent this specific offer id (see gpu list)")
    p.add_argument("--num-gpus", type=int, default=1)
    p.add_argument("--max-price", type=float)
    p.add_argument("--disk", type=int)
    p.add_argument("--timeout", type=int, default=1500)
    p.add_argument("-y", "--yes", action="store_true")

    for name, h in [("init", "re-push tools/config/credentials and run ws-init (idempotent)"),
                    ("code", "open the instance's project in VS Code")]:
        p = sp.add_parser(name, help=h)
        p.add_argument("alias")
        if name == "code":
            p.add_argument("--path", default=REMOTE_PROJECT)
    sp.add_parser("status", help="list instances")
    p = sp.add_parser("ssh", help="ssh into an instance (optionally run a command)")
    p.add_argument("alias")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p = sp.add_parser("tunnel", help="forward a port, e.g. gpu tunnel dev 6006")
    p.add_argument("alias")
    p.add_argument("ports", help="LOCAL[:REMOTE]")

    for d in ("up", "down"):
        p = sp.add_parser(f"sync-{d}", help=f"sync code {'local -> instance' if d == 'up' else 'instance -> local'}")
        p.add_argument("alias")
        p.add_argument("-n", "--dry-run", action="store_true", help="show the plan only")
        p.add_argument("--force", action="store_true",
                       help="make the destination match the source, overwriting its changes (combine with --only)")
        p.add_argument("--delete", action="store_true", help="propagate deletions (only of files unchanged at the destination)")
        p.add_argument("--only", nargs="+", metavar="PATH", help="limit to these files/directories")
    p = sp.add_parser("diff", help="show sync status, or diff one file between instance and local")
    p.add_argument("alias")
    p.add_argument("path", nargs="?")
    p = sp.add_parser("git-push", help="send local git history to the instance (for remote commits)")
    p.add_argument("alias")

    for name in ("stop", "start", "destroy"):
        p = sp.add_parser(name, help=f"{name} an instance")
        p.add_argument("alias")
        p.add_argument("-y", "--yes", action="store_true")
        p.add_argument("--skip-checks", action="store_true", help="don't check for unsynced code/checkpoints")
        p.add_argument("--timeout", type=int, default=900)

    p = sp.add_parser("image", help="build/push the remote image, or show the configured one")
    p.add_argument("action", choices=["build", "show"])
    p.add_argument("--push", action="store_true", help="push and record the digest in infra/docker/IMAGE")

    sp.add_parser("setup-ssh", help="create the Vast ssh key and register it with your account")
    p = sp.add_parser("gcs-setup", help="create bucket + bucket-scoped service account, upload Isaac Gym")
    p.add_argument("--gcp-project", help="default: gcs.project, then gcloud's current project")
    p.add_argument("--key-only", action="store_true",
                   help="collaborators: only write your own key for the owner's service account")

    a = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # keep stdout/stderr messages in order
    cfg = load_config()
    handlers = {
        "list": cmd_list, "launch": cmd_launch, "init": cmd_init, "status": cmd_status, "ssh": cmd_ssh,
        "code": cmd_code, "tunnel": cmd_tunnel, "diff": cmd_diff, "git-push": cmd_git_push,
        "image": cmd_image, "setup-ssh": cmd_setup_ssh, "gcs-setup": cmd_gcs_setup,
        "sync-up": lambda c, x: cmd_sync(c, x, "up"), "sync-down": lambda c, x: cmd_sync(c, x, "down"),
        "stop": lambda c, x: cmd_lifecycle(c, x, "stop"), "start": lambda c, x: cmd_lifecycle(c, x, "start"),
        "destroy": lambda c, x: cmd_lifecycle(c, x, "destroy"),
    }
    handlers[a.cmd](cfg, a)


if __name__ == "__main__":
    main()
