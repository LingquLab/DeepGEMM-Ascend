#!/usr/bin/env bash
# Apply the cluster proxy to this Git invocation and its submodule children.
export http_proxy="${MEGAMOE_GIT_PROXY-http://141.1.171.5:55667}"
export https_proxy="$http_proxy"
exec git -c "http.proxy=$http_proxy" "$@"
