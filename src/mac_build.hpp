#pragma once
#include "makoxc/makoxc.h"
#include "mac.hpp"
#include <array>
namespace makoxc {
void build_basis(const makoxc_system&, Basis&);
void build_cells(const makoxc_system&, int rank, int nranks, bool keep_all, GridCells&);
}
