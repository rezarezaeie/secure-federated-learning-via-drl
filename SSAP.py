from mn_wifi.net import Mininet_wifi
from mn_wifi.node import Station, OVSKernelAP
from mininet.node import OVSSwitch, RemoteController
from mn_wifi.link import wmediumd
from mn_wifi.cli import CLI
from mn_wifi.wmediumdConnector import interference
import random
import numpy as np
import time
import os
import subprocess
from collections import defaultdict


# Clean up previous network state
def cleanup():
    print("*** Cleaning up previous network state...")
    subprocess.call('sudo mn -c', shell=True)
    subprocess.call('sudo killall wmediumd', shell=True, stderr=subprocess.PIPE)
    subprocess.call('sudo killall -9 hostapd', shell=True, stderr=subprocess.PIPE)
    subprocess.call('sudo rm -f /tmp/mn*', shell=True)
    # Avoid killing ryu-manager to prevent controller termination
    print("*** Cleanup done")


def setup_network(num_stations=60, num_aps=6):
    net = Mininet_wifi(link=wmediumd, wmediumd_mode=interference)

    # Controller setup
    net.addController('c0', controller=RemoteController, ip='127.0.0.1', port=6653)

    # Create switches
    switches = [net.addSwitch(f's{i + 1}', cls=OVSSwitch) for i in range(num_aps)]

    # Create APs
    aps = [net.addAccessPoint(f'ap{i + 1}', ssid=f'ap-{i + 1}', mode='g', channel=str(i + 1),
                              position=f'{50 + i * 20},50,0', cls=OVSKernelAP) for i in range(num_aps)]

    # Create stations
    stations = []
    for i in range(num_aps):
        for j in range(num_stations // num_aps):
            sta = net.addStation(f'sta{i * 10 + j + 1}', ip=f'10.0.0.{i * 10 + j + 1}/24',
                                 position=f'{50 + i * 20},{60 + j * 10},0', wlans=1)
            stations.append(sta)

    # Configure wifi nodes
    net.configureWifiNodes()

    # Add links
    for i, ap in enumerate(aps):
        net.addLink(ap, switches[i], port1=1, port2=1)

    # Build and start the network
    net.build()
    c0.start()
    for s in switches:
        s.start([c0])
    for ap in aps:
        ap.start([c0])

    print("*** Waiting for network to stabilize...")
    time.sleep(20)  # Increased to 20 seconds for Ryu stability

    return net, stations


def simulate_interactions_and_ddos(stations, net, ddos_proportion=0.1, duration=120):
    num_stations = len(stations)
    interactions = np.zeros((num_stations, num_stations))
    timestamps = [[] for _ in range(num_stations)]
    traffic_stats = defaultdict(lambda: {'packet_count': 0, 'byte_count': 0, 'connections': set()})

    # Select malicious nodes for DDoS
    num_malicious = int(num_stations * ddos_proportion)
    malicious_indices = random.sample(range(num_stations), num_malicious)
    malicious_nodes = [f'sta{i + 1}' for i in malicious_indices]

    # Start traffic capture
    pcap_file = '/tmp/traffic.pcap'
    print("*** Starting traffic capture...")
    subprocess.Popen(f'sudo tcpdump -i any -w {pcap_file}', shell=True)

    # Simulate interactions (normal traffic)
    print("*** Simulating normal interactions...")
    for i, sta1 in enumerate(stations):
        for j, sta2 in enumerate(stations):
            if i != j and random.random() < 0.2:
                start_time = time.time()
                sta1.cmd(f'ping -c 1 {sta2.IP()} &')
                time.sleep(0.01)
                end_time = time.time()
                interactions[i][j] += 1
                timestamps[i].append((start_time, end_time))

    # Simulate DDoS traffic
    print("*** Simulating DDoS traffic...")
    for node in malicious_nodes:
        sta = net.get(node)
        sta.cmd('hping3 --flood --syn -d 100 10.0.0.254 &')  # SYN Flood to server

    # Simulate normal traffic for non-malicious nodes
    for i, sta in enumerate(stations):
        if f'sta{i + 1}' not in malicious_nodes:
            sta.cmd('ping -c 20 -i 0.1 10.0.0.254 &')  # Increased ping count and rate

    # Run simulation for specified duration
    print(f"*** Running simulation for {duration} seconds...")
    time.sleep(duration)

    # Stop traffic capture
    print("*** Stopping traffic capture...")
    subprocess.call('sudo pkill tcpdump', shell=True)

    # Process pcap file to extract traffic features
    print("*** Processing traffic features...")
    traffic_stats = process_traffic(pcap_file, stations)

    # Calculate security features
    packet_rates = np.zeros(num_stations, dtype=np.float32)
    connections = np.zeros(num_stations, dtype=np.float32)
    data_volumes = np.zeros(num_stations, dtype=np.float32)
    deviations = np.zeros(num_stations, dtype=np.float32)

    for i in range(num_stations):
        packet_rates[i] = traffic_stats[i]['packet_count'] / duration
        connections[i] = len(traffic_stats[i]['connections'])
        data_volumes[i] = traffic_stats[i]['byte_count'] / duration

    # Calculate deviation
    normal_indices = [i for i in range(num_stations) if i not in malicious_indices]
    if normal_indices:
        mean_features = np.array([
            np.mean(packet_rates[normal_indices]),
            np.mean(connections[normal_indices]),
            np.mean(data_volumes[normal_indices])
        ])
        for i in range(num_stations):
            features = np.array([packet_rates[i], connections[i], data_volumes[i]])
            deviations[i] = np.sqrt(np.sum((features - mean_features) ** 2))

    return interactions, timestamps, (packet_rates, connections, data_volumes, deviations), malicious_indices


def process_traffic(pcap_file, stations):
    from scapy.all import rdpcap, IP, TCP
    traffic_stats = defaultdict(lambda: {'packet_count': 0, 'byte_count': 0, 'connections': set()})
    try:
        packets = rdpcap(pcap_file)
        for pkt in packets:
            if IP in pkt:
                src_ip = pkt[IP].src
                if '10.0.0.' in src_ip:
                    device_id = int(src_ip.split('.')[-1]) - 1
                    traffic_stats[device_id]['packet_count'] += 1
                    traffic_stats[device_id]['byte_count'] += len(pkt)
                    if TCP in pkt:
                        conn_key = (src_ip, pkt[TCP].sport, pkt[IP].dst, pkt[TCP].dport)
                        traffic_stats[device_id]['connections'].add(conn_key)
    except Exception as e:
        print(f"Error processing pcap: {e}")
    return traffic_stats


def save_files(interactions, timestamps, security_features, output_dir=None):
    # Use the directory of the script as output_dir
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    # Save interactions
    np.savetxt(os.path.join(output_dir, 'interactions.txt'), interactions, delimiter=',')

    # Save timestamps
    with open(os.path.join(output_dir, 'timestamps.txt'), 'w') as f:
        for i, ts in enumerate(timestamps):
            f.write(f"device_{i}: {ts}\n")

    # Save security features
    packet_rates, connections, data_volumes, deviations = security_features
    with open(os.path.join(output_dir, 'traffic_features.txt'), 'w') as f:
        for i in range(len(packet_rates)):
            f.write(
                f'device_{i}: [{packet_rates[i]:.2f}, {connections[i]:.0f}, {data_volumes[i]:.2f}, {deviations[i]:.2f}]\n')


if __name__ == '__main__':
    # Clean up before starting
    cleanup()

    # Setup and run network
    net, stations = setup_network(num_stations=60, num_aps=6)
    interactions, timestamps, security_features, malicious_indices = simulate_interactions_and_ddos(stations, net,
                                                                                                    ddos_proportion=0.1)

    # Save results in the same directory as the script
    save_files(interactions, timestamps, security_features)

    # Print malicious nodes for verification
    print(f"Malicious nodes: {[f'sta{i + 1}' for i in malicious_indices]}")

    # Start CLI
    CLI(net)

    # Clean up after stopping
    net.stop()
    cleanup()