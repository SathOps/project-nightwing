#!/usr/bin/env bash
# Downloads the two CC-licensed drone clips used for the real-video demo (~24 MB total)
# from Wikimedia Commons (480p transcodes). Attribution: see README "Licence, data and models".
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/videos
UA="nightwing-sample-fetch/1.0"
base="https://upload.wikimedia.org/wikipedia/commons/transcoded"
curl -fL -A "$UA" -o data/videos/glencoe_station.webm \
  "$base/4/4b/Glencoe_ON_train_station_360_drone_4k_2017-10-18.webm/Glencoe_ON_train_station_360_drone_4k_2017-10-18.webm.480p.vp9.webm"
curl -fL -A "$UA" -o data/videos/oak_park_residential.webm \
  "$base/8/86/Drone_video_of_residential_neighborhood_near_Frank_Lloyd_Wright%27s_home_and_studio_in_Oak_Park_%2C_IL.webm/Drone_video_of_residential_neighborhood_near_Frank_Lloyd_Wright%27s_home_and_studio_in_Oak_Park_%2C_IL.webm.480p.vp9.webm"
ls -lh data/videos
