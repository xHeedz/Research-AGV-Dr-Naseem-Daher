# Datasets

The recordings are not part of this repository. Every user obtains them from the provider and accepts the licence there. All of them are brought into the same form: one row per vehicle and second with speed, acceleration, gap to the vehicle ahead and lane offset.

## Sources

| Dataset | Content | Where to obtain it | Access | Licence |
|---|---|---|---|---|
| UAH DriveSet | six drivers asked to drive normally, drowsily or aggressively | [robesafe.uah.es](http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/) | download | non commercial use, no redistribution |
| highD, exiD, inD, rounD | drone recordings of German motorways, ramps, intersections and roundabouts | [levelxdata.com](https://levelxdata.com/) | request | research licence, no redistribution |
| NGSIM | US 101, I 80 and Lankershim Boulevard | [data.transportation.gov](https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj) | download | CC BY-SA 3.0 |
| pNEUMA | centre of Athens | [open-traffic.epfl.ch](https://open-traffic.epfl.ch/), [doi 10.5281/zenodo.10491409](https://doi.org/10.5281/zenodo.10491409) | download | CC BY-NC 4.0 |
| Delhi and Noida | drone recordings of mixed traffic | [doi 10.5281/zenodo.17745347](https://doi.org/10.5281/zenodo.17745347) | download | CC BY 4.0 |
| DLR Urban Traffic 1.2.0 | intersection in Braunschweig | [doi 10.5281/zenodo.14773161](https://doi.org/10.5281/zenodo.14773161) | download | CC BY-NC-SA 4.0 |

Simulated drivers come from the traffic simulator SUMO and need no recording (`scripts/simulate_drivers.py`).

## Folder structure

```
data/recordings/
    uah/              folders D1 to D6
    highD/  exiD/  inD/  rounD/      files XX_recordingMeta.csv, XX_tracksMeta.csv, XX_tracks.csv
    pneuma/           20181024_d1_0830_0900.csv to 20181024_d10_0830_0900.csv
    india/            DEL_4.csv, DEL_5.csv, NDA_1.csv, NDA_2.csv
    ngsim.csv         the combined file of all sites
    braunschweig.zip  the archive as downloaded
```

Another location can be given in the environment variable `AGV_RECORDINGS_DIR`.

## What is measured

| Source | Gap to the vehicle ahead | Lane offset | Ground truth |
|---|---|---|---|
| UAH DriveSet | phone camera; unknown when no vehicle is detected | phone camera | instruction given to the driver |
| Simulation | from the simulator | from the simulator | planted driver type |
| highD, exiD | from the file | from the file | rule broken later |
| NGSIM | from the file | distance from the median path of the lane | rule broken later |
| inD, rounD, pNEUMA, Braunschweig | nearest vehicle ahead, from the positions | unknown | rule broken later |
| Delhi and Noida | nearest vehicle whose body overlaps sideways, from the positions | unknown | rule broken later |

All inputs at a given second come from that second and earlier ones. The speed is not smoothed, and the acceleration is the change of speed since the second before. For NGSIM the speed is the slope of the positions of the last second, because the speeds in the file are noisy. The cleaning rules are listed in `datasets/cleaning.py`.

The providers process their recordings before publication. The positions and speeds of highD, for example, were smoothed by the provider with the whole track. This cannot be undone here.

## References

- E. Romera, L. M. Bergasa and R. Arroyo, "Need data for driver behaviour analysis? Presenting the public UAH DriveSet," IEEE ITSC, 2016.
- R. Krajewski et al., "The highD dataset," IEEE ITSC, 2018.
- J. Bock et al., "The inD dataset," IEEE IV, 2020.
- R. Krajewski et al., "The rounD dataset," IEEE ITSC, 2020.
- T. Moers et al., "The exiD dataset," IEEE IV, 2022.
- U.S. Federal Highway Administration, "Next Generation Simulation (NGSIM) vehicle trajectories and supporting data," 2016.
- E. Barmpounakis and N. Geroliminis, "On the new era of urban traffic monitoring with massive drone data," Transportation Research Part C, vol. 111, 2020.
- Y. Ali et al., "Microscopic vehicle trajectory datasets from UAV-collected video for heterogeneous, area-based urban traffic," arXiv 2512.11898, 2025.
- C. Schicktanz et al., "The DLR urban traffic dataset (DLR-UT)," IEEE IV, 2025.
- P. A. Lopez et al., "Microscopic traffic simulation using SUMO," IEEE ITSC, 2018.
