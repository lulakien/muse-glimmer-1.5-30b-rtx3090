#!/usr/bin/env bash
# agent profile: the same server as general.sh since the draft length adapts by itself (it used to be general with 10
# fixed drafts). Kept so that existing scripts work.
exec "$(cd "$(dirname "$0")" && pwd)/general.sh" "$@"
