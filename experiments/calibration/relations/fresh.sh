#!/bin/sh
set -eu
"$1" -Bu unseen.py "$2/unseen"
"$1" -Bu fresh.py "$2"
