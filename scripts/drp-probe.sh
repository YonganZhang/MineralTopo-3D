#!/usr/bin/env bash
set -u
export LC_ALL=C
curl -V|head -2
for id in 265 305 263;do
  base="https://web.corral.tacc.utexas.edu/digitalporousmedia"
  for flags in "--http1.1 --tlsv1.2 --tls-max 1.2" "--http1.1 --tlsv1.3" "--http2 --tlsv1.2"; do
    echo "$id $flags"
    curl -sSL $flags --range 0-63 --max-filesize 1048576 --max-time 10 --connect-timeout 6 -o /dev/null -w 'HTTP %{http_code} %{http_version} bytes=%{size_download}\n' "$base/archive/DRP-$id/DRP-${id}_archive.zip" 2>&1
  done
  curl -sSL --max-time 10 -o /dev/null -w "$id directory HTTP %{http_code}\n" "$base/DRP-$id/" 2>&1
done
