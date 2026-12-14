import re

with open('benchmarks/LBM-INCLINED-POISEUILLE-BFL/run.py', 'r') as f:
    content = f.read()

# Replace apply_boundary_conditions to use a copy for reading
old_bc = '''    def apply_boundary_conditions(self):
        """Apply boundary conditions on top and bottom walls."""
        if self.wall_bc == 'staircase':
            # Staircase: halfway bounce-back on all boundary links
            for d in range(1, 9):
                opp = OPPOSITE[d]
                # Bottom wall links
                mask_b = self.fluid_mask & (self.q_bottom[d] > 0)
                if mask_b.any():
                    f_d_nb = np.roll(np.roll(self.f[d], -C[d,0], axis=0), -C[d,1], axis=1)
                    self.f[opp, :, :][mask_b] = f_d_nb[mask_b]
                    
                # Top wall links
                mask_t = self.fluid_mask & (self.q_top[d] > 0)
                if mask_t.any():
                    f_d_nb = np.roll(np.roll(self.f[d], -C[d,0], axis=0), -C[d,1], axis=1)
                    self.f[opp, :, :][mask_t] = f_d_nb[mask_t]
                    
        elif self.wall_bc == 'bfl':
            # BFL interpolated bounce-back
            for d in range(1, 9):
                opp = OPPOSITE[d]
                sc = self.normal_x * C[d,0] + self.normal_y * C[d,1]
                if abs(sc) < 1e-12: continue
                
                # Bottom wall
                mask_b = self.fluid_mask & (self.q_bottom[d] > 0)
                if mask_b.any():
                    # Flatten to 1D for safe indexing
                    f_flat = self.f[d].ravel()
                    f_opp_flat = self.f[opp, :, :].ravel()
                    mask_flat = mask_b.ravel()
                    
                    f_d_nb = np.roll(np.roll(f_flat, -C[d,0], axis=0), -C[d,1], axis=0)
                    f_d_nn = np.roll(np.roll(f_flat, -2*C[d,0], axis=0), -2*C[d,1], axis=0)
                    
                    q_b = self.q_bottom[d].ravel()[mask_flat]
                    case1 = q_b < 0.5
                    case2 = ~case1
                    
                    f_bc_b = np.zeros_like(f_d_nb[mask_flat])
                    f_bc_b[case1] = 2 * q_b[case1] * f_d_nb[mask_flat][case1] + (1 - 2 * q_b[case1]) * f_d_nn[mask_flat][case1]
                    f_bc_b[case2] = f_d_nb[mask_flat][case2] / (2 * q_b[case2]) + (2 * q_b[case2] - 1) / (2 * q_b[case2]) * f_opp_flat[mask_flat][case2]
                    
                    # Scatter back
                    self.f[opp, :, :][mask_b] = f_bc_b

                # Top wall
                mask_t = self.fluid_mask & (self.q_top[d] > 0)
                if mask_t.any():
                    f_flat = self.f[d].ravel()
                    f_opp_flat = self.f[opp, :, :].ravel()
                    mask_flat = mask_t.ravel()
                    
                    f_d_nb = np.roll(np.roll(f_flat, -C[d,0], axis=0), -C[d,1], axis=0)
                    f_d_nn = np.roll(np.roll(f_flat, -2*C[d,0], axis=0), -2*C[d,1], axis=0)
                    
                    q_t = self.q_top[d].ravel()[mask_flat]
                    case1 = q_t < 0.5
                    case2 = ~case1
                    
                    f_bc_t = np.zeros_like(f_d_nb[mask_flat])
                    f_bc_t[case1] = 2 * q_t[case1] * f_d_nb[mask_flat][case1] + (1 - 2 * q_t[case1]) * f_d_nn[mask_flat][case1]
                    f_bc_t[case2] = f_d_nb[mask_flat][case2] / (2 * q_t[case2]) + (2 * q_t[case2] - 1) / (2 * q_t[case2]) * f_opp_flat[mask_flat][case2]
                    
                    self.f[opp, :, :][mask_t] = f_bc_t'''

new_bc = '''    def apply_boundary_conditions(self):
        """Apply boundary conditions on top and bottom walls."""
        # Read from a snapshot to avoid in-place modification artifacts
        f_read = self.f.copy()
        
        if self.wall_bc == 'staircase':
            # Staircase: halfway bounce-back on all boundary links
            for d in range(1, 9):
                opp = OPPOSITE[d]
                # Bottom wall links
                mask_b = self.fluid_mask & (self.q_bottom[d] > 0)
                if mask_b.any():
                    f_d_nb = np.roll(np.roll(f_read[d], -C[d,0], axis=0), -C[d,1], axis=1)
                    self.f[opp, :, :][mask_b] = f_d_nb[mask_b]
                    
                # Top wall links
                mask_t = self.fluid_mask & (self.q_top[d] > 0)
                if mask_t.any():
                    f_d_nb = np.roll(np.roll(f_read[d], -C[d,0], axis=0), -C[d,1], axis=1)
                    self.f[opp, :, :][mask_t] = f_d_nb[mask_t]
                    
        elif self.wall_bc == 'bfl':
            # BFL interpolated bounce-back
            for d in range(1, 9):
                opp = OPPOSITE[d]
                sc = self.normal_x * C[d,0] + self.normal_y * C[d,1]
                if abs(sc) < 1e-12: continue
                
                # Bottom wall
                mask_b = self.fluid_mask & (self.q_bottom[d] > 0)
                if mask_b.any():
                    # Flatten to 1D for safe indexing
                    f_flat = f_read[d].ravel()
                    f_opp_flat = f_read[opp, :, :].ravel()
                    mask_flat = mask_b.ravel()
                    
                    f_d_nb = np.roll(np.roll(f_flat, -C[d,0], axis=0), -C[d,1], axis=0)
                    f_d_nn = np.roll(np.roll(f_flat, -2*C[d,0], axis=0), -2*C[d,1], axis=0)
                    
                    q_b = self.q_bottom[d].ravel()[mask_flat]
                    case1 = q_b < 0.5
                    case2 = ~case1
                    
                    f_bc_b = np.zeros_like(f_d_nb[mask_flat])
                    f_bc_b[case1] = 2 * q_b[case1] * f_d_nb[mask_flat][case1] + (1 - 2 * q_b[case1]) * f_d_nn[mask_flat][case1]
                    f_bc_b[case2] = f_d_nb[mask_flat][case2] / (2 * q_b[case2]) + (2 * q_b[case2] - 1) / (2 * q_b[case2]) * f_opp_flat[mask_flat][case2]
                    
                    # Scatter back
                    self.f[opp, :, :][mask_b] = f_bc_b

                # Top wall
                mask_t = self.fluid_mask & (self.q_top[d] > 0)
                if mask_t.any():
                    f_flat = f_read[d].ravel()
                    f_opp_flat = f_read[opp, :, :].ravel()
                    mask_flat = mask_t.ravel()
                    
                    f_d_nb = np.roll(np.roll(f_flat, -C[d,0], axis=0), -C[d,1], axis=0)
                    f_d_nn = np.roll(np.roll(f_flat, -2*C[d,0], axis=0), -2*C[d,1], axis=0)
                    
                    q_t = self.q_top[d].ravel()[mask_flat]
                    case1 = q_t < 0.5
                    case2 = ~case1
                    
                    f_bc_t = np.zeros_like(f_d_nb[mask_flat])
                    f_bc_t[case1] = 2 * q_t[case1] * f_d_nb[mask_flat][case1] + (1 - 2 * q_t[case1]) * f_d_nn[mask_flat][case1]
                    f_bc_t[case2] = f_d_nb[mask_flat][case2] / (2 * q_t[case2]) + (2 * q_t[case2] - 1) / (2 * q_t[case2]) * f_opp_flat[mask_flat][case2]
                    
                    self.f[opp, :, :][mask_t] = f_bc_t'''

content = content.replace(old_bc, new_bc)

with open('benchmarks/LBM-INCLINED-POISEUILLE-BFL/run.py', 'w') as f:
    f.write(content)
print("Fixed BC in-place modification bug.")
