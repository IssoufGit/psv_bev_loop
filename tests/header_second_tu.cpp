// A second translation unit that includes psv_bev_loop.hpp, linked into psv_header_check with
// header_check.cpp: the program only links if the header can be included in several files.
#include "psv_bev_loop.hpp"

int secondTranslationUnitOrbFeatures() {
    const PSV_BEV_LOOP lcd;
    return lcd.getConfig().num_orb_features;
}
