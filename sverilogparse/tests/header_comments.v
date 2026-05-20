// Top-of-file comment blocks with empty lines between paragraphs —
// the dominant shape in human-written Verilog headers (license
// blocks, design notes, IP integration docs).
//
// The line above this one is `//\n` — an empty line comment.
// Before this fix, sverilogparse's line-comment matcher required at
// least one non-newline character after `//`, so the empty form
// failed parsing and consumers either had to strip the blank or
// switch to /* ... */ block comments.
//
// Mirror the typical "Copyright YYYY ..." + "Licensed under ..."
// header layout that every foundry IP cell ships with.

module header_comments_test (
  input  CLK,
  output Q
);
endmodule
