#!/bin/sh
set -eu
"$1" -Bu order.py "$2" "$3" "$4"
"$1" -Bu score.py "$2" "$3" "$4"
