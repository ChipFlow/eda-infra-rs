// ANSI-style port declarations (Verilog 2001 / SystemVerilog form).
// Each port carries its direction + optional width inline rather than
// in separate body-level `input`/`output` declarations.
// Mirrors `gf180mcu_ocd_ip_sram__sram1024x8m8wm1__blackbox.v` from the
// upstream RTimothyEdwards/gf180mcu_ocd_ip_sram repo, down to the
// `(* blackbox *)` attribute, inline `//` port comments, and the
// per-port `input` / `output` qualifiers.

(* blackbox *)
module ansi_ports_test (
  input         CLK,
  input         CEN,    //Chip Enable Negative
  input         GWEN,   //Global Write Enable Negative
  input  [7:0]  WEN,    //Write Enable Negative
  input  [9:0]  A,
  input  wire   D_BIT,  // explicit `wire` net-type allowed
  input  [7:0]  D,
  output [7:0]  Q
);
endmodule
