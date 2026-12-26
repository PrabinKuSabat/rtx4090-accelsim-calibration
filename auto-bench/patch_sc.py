import os

SRC = os.path.expanduser("$ADA_ROOT/release/lab/conversion-review/gpu-simulator/gpgpu-sim/src/gpgpu-sim")

def edit(fname, old, new):
    p = os.path.join(SRC, fname)
    txt = open(p).read()
    if new in txt:
        print("ALREADY PATCHED:", fname)
        return
    assert txt.count(old) == 1, "%s: expected 1 match, got %d for:\n%s" % (fname, txt.count(old), old)
    with open(p, "w") as f:
        f.write(txt.replace(old, new, 1))
    print("PATCHED:", fname)

# 1. mem_fetch.h
edit("mem_fetch.h",
"""  bool can_combine_store() const;
  bool combine_store(mem_fetch *other);""",
"""  bool can_combine_store(bool allow_full_sector = false) const;
  bool combine_store(mem_fetch *other, bool allow_same_warp = false,
                     bool allow_overlap = false);""")

# 2. mem_fetch.cc
edit("mem_fetch.cc",
"""bool mem_fetch::can_combine_store() const {
  return get_type() == WRITE_REQUEST && get_access_type() == GLOBAL_ACC_W &&
         get_data_size() == SECTOR_SIZE && get_access_sector_mask().count() == 1 &&
         m_inst && !m_inst->empty() && m_inst->allow_store_combine &&
         !isatomic() && get_access_byte_mask().any() &&
         get_access_byte_mask().count() < SECTOR_SIZE;
}

// Only merge disjoint stores from different warps at the same PC.
// A load, conflicting write, or different instruction terminates the group.
bool mem_fetch::combine_store(mem_fetch *other) {
  if (!other->can_combine_store() || get_addr() != other->get_addr() ||
      get_access_sector_mask() != other->get_access_sector_mask() ||
      get_sid() != other->get_sid() || get_streamID() != other->get_streamID() ||
      get_pc() != other->get_pc() ||
      (get_access_byte_mask() & other->get_access_byte_mask()).any())
    return false;
  for (auto *p = this; p; p = p->m_combined_store)
    if (p->get_wid() == other->get_wid()) return false;""",
"""bool mem_fetch::can_combine_store(bool allow_full_sector) const {
  const size_t nbytes = get_access_byte_mask().count();
  const bool sz_ok = allow_full_sector ? (nbytes <= SECTOR_SIZE)
                                       : (nbytes < SECTOR_SIZE);
  return get_type() == WRITE_REQUEST && get_access_type() == GLOBAL_ACC_W &&
         get_data_size() == SECTOR_SIZE && get_access_sector_mask().count() == 1 &&
         m_inst && !m_inst->empty() && m_inst->allow_store_combine &&
         !isatomic() && get_access_byte_mask().any() && sz_ok;
}

// Mode-gated write-through sector coalescing in the L1D miss queue.
// Mode 0 preserves strict disjoint/diff-warp/same-PC merging.
bool mem_fetch::combine_store(mem_fetch *other, bool allow_same_warp,
                              bool allow_overlap) {
  if (!other->can_combine_store(allow_overlap) ||
      get_addr() != other->get_addr() ||
      get_access_sector_mask() != other->get_access_sector_mask() ||
      get_sid() != other->get_sid() || get_streamID() != other->get_streamID())
    return false;
  if (!allow_overlap &&
      (get_access_byte_mask() & other->get_access_byte_mask()).any())
    return false;
  if (!allow_same_warp) {
    if (get_pc() != other->get_pc()) return false;
    for (auto *p = this; p; p = p->m_combined_store)
      if (p->get_wid() == other->get_wid()) return false;
  }""")

# 3. gpu-sim.h
edit("gpu-sim.h",
"""  unsigned l1_store_combine_cycles() const { return m_l1_store_combine_cycles; }""",
"""  unsigned l1_store_combine_cycles() const { return m_l1_store_combine_cycles; }
  unsigned l1_store_combine_mode() const { return m_l1_store_combine_mode; }""")
edit("gpu-sim.h",
"""  unsigned m_l1_store_combine_cycles = 0;""",
"""  unsigned m_l1_store_combine_cycles = 0;
  unsigned m_l1_store_combine_mode = 0;""")

# 4. gpu-sim.cc
edit("gpu-sim.cc",
"""  option_parser_register(opp, "-gpgpu_l1_store_combine_cycles", OPT_UINT32,
                         &m_l1_store_combine_cycles,
                         "Hold partial L1D write-through sectors for combining "
                         "(cycles, 0 disables)", "0");""",
"""  option_parser_register(opp, "-gpgpu_l1_store_combine_cycles", OPT_UINT32,
                         &m_l1_store_combine_cycles,
                         "Hold partial L1D write-through sectors for combining "
                         "(cycles, 0 disables)", "0");
  option_parser_register(
      opp, "-gpgpu_l1_store_combine_mode", OPT_UINT32,
      &m_l1_store_combine_mode,
      "L1D store combine mode (0=strict, 1=same_warp, 2=+overlap, 3=+cross_pc)",
      "0");""")

# 5. gpu-cache.h
edit("gpu-cache.h",
"""  unsigned m_store_combine_cycles = 0;""",
"""  unsigned m_store_combine_cycles = 0;
  unsigned m_store_combine_mode = 0;""")

# 6. gpu-cache.cc
edit("gpu-cache.cc",
"""    if (m_store_combine_cycles && mf->can_combine_store()) {
      const auto now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
      // The miss queue receives a 32-bit timestamp, which can wrap.
      wait = static_cast<unsigned>(now - mf->status_time()) <
             m_store_combine_cycles;
      for (size_t i = 1; i < m_miss_queue.size();) {
        mem_fetch *next = m_miss_queue[i];
        if (!next->can_combine_store() || next->get_pc() != mf->get_pc() ||
            next->get_streamID() != mf->get_streamID()) {
          wait = false;
          break;
        }
        if (next->get_addr() != mf->get_addr()) {
          ++i;
          continue;
        }
        if (!mf->combine_store(next)) {
          wait = false;
          break;
        }
        m_miss_queue.erase(m_miss_queue.begin() + i);
        m_gpu->record_combined_store();
        if (!mf->can_combine_store()) {
          wait = false;
          break;
        }
      }
    }""",
"""    const bool sc_same_warp = (m_store_combine_mode >= 1);
    const bool sc_overlap = (m_store_combine_mode >= 2);
    const bool sc_cross_pc = (m_store_combine_mode >= 3);
    if (m_store_combine_cycles && mf->can_combine_store(sc_overlap)) {
      const auto now = m_gpu->gpu_tot_sim_cycle + m_gpu->gpu_sim_cycle;
      // The miss queue receives a 32-bit timestamp, which can wrap.
      wait = static_cast<unsigned>(now - mf->status_time()) <
             m_store_combine_cycles;
      for (size_t i = 1; i < m_miss_queue.size();) {
        mem_fetch *next = m_miss_queue[i];
        if (!next->can_combine_store(sc_overlap) ||
            (!sc_cross_pc && next->get_pc() != mf->get_pc()) ||
            next->get_streamID() != mf->get_streamID()) {
          wait = false;
          break;
        }
        if (next->get_addr() != mf->get_addr()) {
          ++i;
          continue;
        }
        if (!mf->combine_store(next, sc_same_warp, sc_overlap)) {
          wait = false;
          break;
        }
        m_miss_queue.erase(m_miss_queue.begin() + i);
        m_gpu->record_combined_store();
        if (!mf->can_combine_store(sc_overlap)) {
          wait = false;
          break;
        }
      }
    }""")
edit("gpu-cache.cc",
"""    m_store_combine_cycles = gpu->get_config().l1_store_combine_cycles();""",
"""    m_store_combine_cycles = gpu->get_config().l1_store_combine_cycles();
    m_store_combine_mode = gpu->get_config().l1_store_combine_mode();""")
