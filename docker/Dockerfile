# Ubuntu 20.04 with build tools; env.sh selects bundled Foxy, not base Noetic.
ARG BASE_IMAGE=osrf/ros@sha256:bfb0effabc17db413c112b4aa368a11918fd84aa9470e830b044d7ce72e84f19
FROM ${BASE_IMAGE} AS dependencies
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    INHAND_RUNTIME=/opt/inhand/runtime INHAND_VENV=/opt/inhand/venv \
    INHAND_SOURCE=/workspace/inhand INHAND_BUILD=/workspace/ros-build \
    INHAND_MOSEK=/opt/inhand/mosek
ADD .build/runtime.tar.gz /opt/inhand/runtime/
RUN /usr/bin/python3 -m venv --without-pip /opt/inhand/venv
ARG BASE_IMAGE
ARG RUNTIME_SHA
LABEL org.opencontainers.image.base.name=$BASE_IMAGE \
    org.inhand.runtime.sha256=$RUNTIME_SHA
COPY .build/source/third_party/ /opt/inhand/notices/
COPY .build/source/THIRD_PARTY_NOTICES.md /opt/inhand/notices/THIRD_PARTY_NOTICES.md
ENTRYPOINT []
CMD ["/bin/bash"]

FROM dependencies AS application
ARG SOURCE_REV
LABEL org.opencontainers.image.revision=$SOURCE_REV \
    org.opencontainers.image.source="https://github.com/Director-of-G/in_hand_manipulation_2" \
    org.opencontainers.image.licenses="MIT AND CC-BY-NC-4.0 AND LicenseRef-ThirdParty"
COPY .build/source/ /workspace/inhand/
COPY .build/source/docker/entrypoint.sh /entrypoint.sh
# Do not invoke run.sh or import Drake here: first-use MOSEK must never enter a
# published image layer. ROS message compilation itself does not need MOSEK.
RUN /workspace/inhand/scripts/build_ros.sh
WORKDIR /workspace/inhand
EXPOSE 7000
ENTRYPOINT ["/entrypoint.sh"]
CMD ["sim"]
