"""Central configuration for the NSFNET QoS multipath study.

Values marked as literature-derived are adopted as experimental settings,
not asserted to be measured properties of the historical NSFNET.
"""

# Chen et al. (2024) use 10 Gbps-class link bandwidth in their topology
# experiments. We adopt 10 Gbit/s as a uniform capacity scenario on the
# 2023 NSFNET physical-link set; this is an explicit modelling assumption.
DEFAULT_CAPACITY_GBPS = 10.0

# Approximate propagation speed in standard single-mode optical fibre.
# This is a physical modelling assumption, not a measured per-link value.
FIBER_PROPAGATION_SPEED_M_PER_S = 2.0e8

# Standard Ethernet MTU-sized packet used for the initial analytical model.
PACKET_SIZE_BYTES = 1500

# Number of synthetic demand matrices generated for each traffic model.
DEMAND_MATRICES_PER_MODEL = 200

# K=3 is consistent with the k-shortest-path setting investigated by
# Sartzetakis & Varvarigos (2023). In our work it is the candidate-path cap.
K_CANDIDATE_PATHS = 3

# Her trafik matrisindeki toplam trafik miktarı (Gbps)
TOTAL_OFFERED_TRAFFIC_GBPS = 10.0

# Gravity modelinde mesafe etkisinin üssü
GRAVITY_BETA = 1.0

# Trafik matrislerinin üretiminde kullanılacak rastgelelik tohumu
TRAFFIC_RANDOM_SEED = 42

