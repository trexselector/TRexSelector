# ==================================================================================
# Install smoke consumer that asks for TRexSelector without REQUIRED.
#
# Driven by run_install_smoke.sh with a dependency of the package disabled: the
# configure must end without an error, with the package not found and its message.
# ==================================================================================
cmake_minimum_required(VERSION 3.24)
project(trex_install_smoke_optional CXX)

find_package(TRexSelector)
if(TRexSelector_FOUND)
    message(FATAL_ERROR "TRexSelector was found although a dependency of it is disabled")
endif()
message(STATUS "optional consumer: TRexSelector not found, as expected: ${TRexSelector_NOT_FOUND_MESSAGE}")
