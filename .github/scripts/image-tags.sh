#!/usr/bin/env bash
# Image names and tags for one matrix entry. Shared by the build jobs and the
# multi-arch merge job, so both always agree on what gets published.
#
# Inputs (environment): image_dir flavour distro python legacy_flavour release
#   releasev0 python_latest python_latestv0 stable ref_branch registry
#   harbor_project push_legacy_aliases
# Outputs (appended to $GITHUB_OUTPUT):
#   tag       the single tag the test steps run against
#   tags      Docker Hub tags, comma-separated
#   osgtags   Harbor tags, comma-separated
#   repos     every image name (no tag) the image is published under, comma-separated
#   suffixes  the tag suffixes, space-separated
set -euo pipefail

name="coffeateam/${flavour}-${distro}"
image="${registry}/${name}"                        # docker.io/coffeateam/...  (Docker Hub, unchanged)
osgimage="hub.opensciencegrid.org/${harbor_project}/${flavour}-${distro}"

# Pre-rename names, published as aliases of the same digest while
# push_legacy_aliases is true. No old name is reused for a different
# flavour, so an existing pull keeps resolving to identical contents.
legacy_image=""
legacy_osgimage=""
if [ "${push_legacy_aliases}" == "true" ] && [ -n "${legacy_flavour}" ]; then
  legacy_name="coffeateam/${legacy_flavour}-${distro}"
  legacy_image="${registry}/${legacy_name}"
  legacy_osgimage="hub.opensciencegrid.org/${harbor_project}/${legacy_flavour}-${distro}"
fi

if [ "${stable}" == "true" ]; then
  if [ "${image_dir}" == 'coffea-base' ]; then
    version_tag="${releasev0}-py${python}"
  else
    version_tag="${release}-py${python}"
  fi
  suffixes="${version_tag} latest-py${python}"
  if [ "${python}" == "${python_latest}" ] || [ "${python}" == "${python_latestv0}" ]; then
    suffixes="latest ${suffixes}"
  fi
elif [ "${ref_branch}" == "refs/heads/main" ]; then
  version_tag="head-py${python}"
  suffixes="${version_tag}"
  if [ "${python}" == "${python_latest}" ] || [ "${python}" == "${python_latestv0}" ]; then
    suffixes="head ${suffixes}"
  fi
else
  version_tag="dev-py${python}"
  suffixes="${version_tag}"
  if [ "${python}" == "${python_latest}" ] || [ "${python}" == "${python_latestv0}" ]; then
    suffixes="dev ${suffixes}"
  fi
fi

tag="${image}:${version_tag}"    # the single tag the test steps run against

tags=""
osgtags=""
for s in ${suffixes}; do
  tags="${tags}${tags:+,}${image}:${s}"
  osgtags="${osgtags}${osgtags:+,}${osgimage}:${s}"
  if [ -n "${legacy_image}" ]; then
    tags="${tags},${legacy_image}:${s}"
    osgtags="${osgtags},${legacy_osgimage}:${s}"
  fi
done

repos="${image},${osgimage}"
if [ -n "${legacy_image}" ]; then
  repos="${repos},${legacy_image},${legacy_osgimage}"
fi

{
  echo "tag=${tag}"
  echo "tags=${tags}"
  echo "osgtags=${osgtags}"
  echo "repos=${repos}"
  echo "suffixes=${suffixes}"
} >> "${GITHUB_OUTPUT}"
