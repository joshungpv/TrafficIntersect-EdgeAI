#!/usr/bin/env sh
# Download public sample street videos (Intel IoT DevKit sample-videos, CC BY 4.0)
# into data/videos/. The first one becomes data/videos/sample.mp4 if that file
# does not exist yet, so `docker compose up` uses it right away.
set -eu
DIR="$(cd "$(dirname "$0")/.." && pwd)/data/videos"
BASE="https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master"
mkdir -p "$DIR"
for name in person-bicycle-car-detection.mp4 car-detection.mp4; do
  if [ -f "$DIR/$name" ]; then
    echo "skip   $name (already there)"
  else
    echo "fetch  $name"
    curl -fL --retry 3 -o "$DIR/$name.part" "$BASE/$name"
    mv "$DIR/$name.part" "$DIR/$name"
  fi
done
if [ ! -f "$DIR/sample.mp4" ]; then
  cp "$DIR/person-bicycle-car-detection.mp4" "$DIR/sample.mp4"
  echo "sample.mp4 <- person-bicycle-car-detection.mp4"
fi
echo "Videos in $DIR:"
ls -lh "$DIR"
echo "License: CC BY 4.0, https://github.com/intel-iot-devkit/sample-videos"
