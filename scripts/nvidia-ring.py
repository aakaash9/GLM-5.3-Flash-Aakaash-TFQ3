"""Validate the setup-cluster.sh profile and live RoCE links for this TensorFold TP4 port.

The profile format is defined by eugr/spark-vllm-docker's DGX Spark cluster setup.
"""
import errno
import ipaddress
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path


NCCL = {
    "NCCL_NET_PLUGIN": "none",
    "NCCL_IB_SUBNET_AWARE_ROUTING": "1",
    "NCCL_IB_MERGE_NICS": "0",
    "NCCL_ALGO": "Ring",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def profile(path):
    """Emit four whitespace-delimited rows; names and addresses are validated first."""
    topology = {"CLUSTER_NODES", "LOCAL_IP", "ETH_IF", "IB_IF", "CLUSTER_LINKS"}
    keys = topology | {"CONTAINER_" + key for key in NCCL}
    values = {}
    for line in path.read_text().splitlines():
        name, sep, raw = line.strip().removeprefix("export ").partition("=")
        if sep and name in keys:
            words = shlex.split(raw, comments=True)
            require(name not in values and len(words) == 1, f"Invalid or repeated {name} in {path}")
            values[name] = words[0]
    require(topology <= values.keys(), f"Missing ring settings: {', '.join(sorted(topology - values.keys()))}")
    # The launcher sets these on every rank. A topology-only profile is sufficient.
    for key, expected in NCCL.items():
        require(values.get("CONTAINER_" + key, expected) == expected, f"The ring profile requires {key}={expected}")
    nodes = [str(ipaddress.IPv4Address(n)) for n in values["CLUSTER_NODES"].split(",")]
    require(len(nodes) == len(set(nodes)) == 4, "Expected four different management addresses")
    require(nodes[0] == values["LOCAL_IP"], "The ring profile must belong to the head (rank 0)")
    nic, hcas = values["ETH_IF"], values["IB_IF"].split(",")
    require(len(hcas) == len(set(hcas)) == 4, "Expected four different RoCE HCAs")
    require(all(re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name) for name in [nic, *hcas]),
            "Invalid management interface or HCA name")

    rails = {(nodes[r], nodes[(r + 1) % 4]): [] for r in range(4)}
    networks = set()
    for link in json.loads(values["CLUSTER_LINKS"]):
        require(isinstance(link, dict) and len(link) == 2, "Invalid CLUSTER_LINKS edge")
        edge = next((e for e in rails if set(e) == link.keys()), None)
        require(edge is not None, "Link joins non-neighbours in CLUSTER_NODES order")
        a, b = [ipaddress.IPv4Interface(link[n] + "/24") for n in edge]
        require(a.network == b.network and a.network not in networks and a.ip != b.ip,
                "Each rail needs its own /24 subnet and two unique endpoints")
        networks.add(a.network)
        rails[edge].append(link)
    require(all(len(links) == 2 for links in rails.values()), "Each neighbouring pair needs two rails")
    for r, node in enumerate(nodes):
        prev = [link[node] for link in rails[nodes[r - 1], node]]
        nxt = [link[node] for link in rails[node, nodes[(r + 1) % 4]]]
        print(r, node, nic, ",".join(hcas), ",".join(prev), ",".join(nxt))


def ip_info(*args):
    return json.loads(subprocess.check_output(["ip", "-j", "-4", *args], text=True))


def check_node(node, master, nic, hcas, prev, nxt):
    """Verify management routing and all live IPv4 RoCEv2 GIDs before launching ranks."""
    management, = ip_info("addr", "show", "dev", nic)
    require(node in {a["local"] for a in management["addr_info"]}, f"{nic} does not own {node}")
    if node != master:
        route, = ip_info("route", "get", master)
        require((route.get("dev"), route.get("prefsrc")) == (nic, node),
                f"Route to the head does not use management address {node} on {nic}")
    prev, nxt = prev.split(","), nxt.split(",")
    expected = set(prev + nxt)
    devices, indices = {}, []
    for hca in hcas.split(","):
        port = Path("/sys/class/infiniband") / hca / "ports/1"
        require(port.joinpath("state").read_text().split(":")[-1].strip() == "ACTIVE", f"Inactive HCA {hca}")
        gids = {}
        for entry in port.joinpath("gids").iterdir():
            try:
                addr = ipaddress.IPv6Address(entry.read_text().strip()).ipv4_mapped
                if addr is None or port.joinpath("gid_attrs/types", entry.name).read_text().strip() != "RoCE v2":
                    continue
                dev = port.joinpath("gid_attrs/ndevs", entry.name).read_text().strip()
            except OSError as error:
                if error.errno in (errno.ENOENT, errno.EINVAL, errno.ENODATA):
                    continue
                raise
            gids.setdefault(str(addr), []).append((int(entry.name), dev))
        found = expected.intersection(gids)
        require(len(found) == 1, f"{hca} needs exactly one of this rank's configured IPv4 RoCEv2 addresses")
        addr, = found
        require(addr not in devices, f"Multiple HCAs claim {addr}")
        _, dev = min(gids[addr])
        interface, = ip_info("addr", "show", "dev", dev)
        require("LOWER_UP" in interface["flags"] and interface["mtu"] == 1500, f"{dev} needs carrier and MTU 1500")
        require(any(a["local"] == addr and a["prefixlen"] == 24 for a in interface["addr_info"]),
                f"{dev} is missing {addr}/24")
        devices[addr] = hca
        indices.append(({i for i, _ in gids[addr]}, len(gids)))
    require(devices.keys() == expected, "The four live rails differ from the ring profile")
    common = set.intersection(*(s for s, _ in indices))
    # With differing indices, NCCL selects a GID per device using AF_INET and RoCE v2.
    require(common or all(n == 1 for _, n in indices), "Ambiguous IPv4 RoCEv2 GIDs for per-device selection")
    print(min(common) if common else "-", ",".join(devices[ip] for ip in prev), ",".join(devices[ip] for ip in nxt))


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["profile"] and len(sys.argv) == 3:
            profile(Path(sys.argv[2]))
        elif sys.argv[1:2] == ["node"] and len(sys.argv) == 8:
            check_node(*sys.argv[2:])
        else:
            raise ValueError("Expected profile PATH or node IP HEAD NIC HCAS PREV_RAILS NEXT_RAILS")
    except (KeyError, OSError, ValueError, TypeError, subprocess.CalledProcessError) as e:
        sys.exit(f"[E_NVIDIA_RING] {e}")
