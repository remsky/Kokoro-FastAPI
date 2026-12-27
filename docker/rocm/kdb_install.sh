#!/bin/bash

set -e

ver() {
    printf "%3d%03d%03d%03d" $(echo "$1" | tr '.' ' ');
}

# Sets GFX_ARCH to default if not set
if [ -z "$GFX_ARCH" ]; then
    echo "WARNING: missing env var GFX_ARCH, using default (this will take longer)"
    GFX_ARCHS=("gfx900" "gfx906" "gfx908" "gfx90a" "gfx942" "gfx1030")
else
    # Convert ; seperated string to array
    IFS=';' read -ra GFX_ARCHS <<< "$GFX_ARCH"
fi

# Sets ROCM_VERSION to "latest" if not set
if [ -z "$ROCM_VERSION" ]; then
    echo "WARNING: missing env var ROCM_VERSION, using latest kdb repo (NOT RECOMMENDED)"
    ROCM_VERSION="latest"
fi

# Set PyTorch version and wheel install path
TORCH_INSTALL_PATH=$(uv pip show torch | grep Location | cut -d" " -f 2)

# Check if Torch installation path exists
if [ ! -d "$TORCH_INSTALL_PATH" ]; then
    echo "Error: Torch installation path '$TORCH_INSTALL_PATH' does not exist."
    exit 1
fi

# Print variable overview
echo "ROCM version: $ROCM_VERSION"
echo "GFX architectures: ${GFX_ARCHS[@]}"
echo "PyTorch installation path: $TORCH_INSTALL_PATH"

# Create directory for extraction
EXTRACT_DIR=extract_miopen_dbs
rm -rf $EXTRACT_DIR
mkdir -p "$EXTRACT_DIR" && cd "$EXTRACT_DIR"

if [[ -f /etc/lsb-release ]]; then
    # Exit if not 20.04, 22.04, or 24.04
    source /etc/lsb-release
    echo "DISTRIB_RELEASE: $DISTRIB_RELEASE"
    if [[ "$DISTRIB_RELEASE" != "20.04" && "$DISTRIB_RELEASE" != "22.04" ]]; then
        if [[ "$ROCM_VERSION" != "latest" && $(ver $ROCM_VERSION) -lt $(ver 6.2) && "$DISTRIB_RELEASE" == "24.04" ]]; then
             echo "ERROR: Unsupported Ubuntu version."
             exit 1
        fi
    fi

    # Hashes from https://repo.radeon.com/rocm/apt/6.4.4/dists/noble/main/binary-amd64/Packages
    KDB_VERSION="3.4.0.60404-129~24.04"
    declare -A KDB_SHA256=(
        [gfx900]="d56d2d8ddfba06b96a853ec495356f92c902e2c2f271d275ce3cd13da6229932"
        [gfx906]="48ede2da184d5ff800ae98898f45356642ec2e4bba6365e56794bbee4110058d"
        [gfx908]="5d87316c4d403387d9ac17ac2c4fb62791491cda12233ae94b8a0ce565cadb9c"
        [gfx90a]="2b486563bd11bc11a67b80822d73e1ca2fcc13b0d348f5757438bd6a8ec8ec41"
        [gfx942]="501a3f9081c41ce974afa7b709223a04b5059e8f1e75eb435c2463b8ae85a3ec"
        [gfx1030]="458b1178551909ec089dbdb29e06f0d82ba618e6a72cc56fe30a2015c6ba6182"
    )

    for arch in "${GFX_ARCHS[@]}"; do
        if [ -z "${KDB_SHA256[$arch]}" ]; then
            echo "ERROR: No pinned MIOpen kernel database for $arch"
            exit 1
        fi

        echo "Downloading .kdb files for rocm-$ROCM_VERSION ($arch arch) ..."
        deb_file="miopen-hip-${arch}kdb_${KDB_VERSION}_amd64.deb"
        wget -nv "https://repo.radeon.com/rocm/apt/$ROCM_VERSION/pool/main/m/miopen-hip-${arch}kdb/$deb_file"
        echo "${KDB_SHA256[$arch]}  $deb_file" | sha256sum -c -
    done

    # Extract all .deb files to local directory
    echo "Extracting deb packages for ${GFX_ARCHS[@]} ..."
    for deb_file in `ls *deb`; do
        echo "Extracting $deb_file..."
        dpkg-deb -xv "$deb_file" . > /dev/null 2>&1
    done

else
    echo "ERROR: Unsupported operating system."
    exit 1
fi

# Copy miopen db files to PyTorch installation path
echo "Copying kdb files to ${TORCH_INSTALL_PATH}/torch/share"
cp -ra opt/rocm-*/share/miopen $TORCH_INSTALL_PATH/torch/share

# Remove downloaded files and extract directory
cd .. && rm -rf $EXTRACT_DIR
echo "Successfully installed MIOpen kernel database files"
