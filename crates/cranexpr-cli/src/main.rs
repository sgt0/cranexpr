use std::process::ExitCode;

use clap::Parser;
use cranexpr_ast::BoundaryMode;
use cranexpr_codegen::component_type::{ComponentType, OutputFormat};
use cranexpr_codegen::{compile_clif, compile_disasm};
use cranexpr_transforms::{PropVisitor, Visitor};

/// Compile an expr and output Cranelift IR or native disassembly.
#[derive(Parser)]
#[command(version)]
struct Args {
  /// The expression to compile.
  expr: String,

  /// Source component type(s). Repeat for multiple input clips.
  #[arg(long, default_value = "f32")]
  src_type: Vec<String>,

  /// Destination type.
  #[arg(long, default_value = "f32")]
  dst_type: String,

  /// Dump the native machine-code disassembly instead of Cranelift IR.
  #[arg(long)]
  disasm: bool,
}

fn parse_component_type(s: &str) -> Option<ComponentType> {
  match s {
    "f32" => Some(ComponentType::F32),
    "f16" => Some(ComponentType::F16),
    "u8" => Some(ComponentType::U8),
    "u16" => Some(ComponentType::U16),
    _ => None,
  }
}

fn parse_output_format(s: &str) -> Option<OutputFormat> {
  if let Some(component) = parse_component_type(s) {
    return Some(component.into());
  }
  let bits = s.strip_prefix('u')?.parse().ok()?;
  (8..=16)
    .contains(&bits)
    .then(|| OutputFormat::integer(bits))
}

fn main() -> ExitCode {
  let args = Args::parse();

  let mut src_types = Vec::with_capacity(args.src_type.len());
  for s in &args.src_type {
    let Some(t) = parse_component_type(s) else {
      eprintln!("unknown src component type: {s}");
      return ExitCode::FAILURE;
    };
    src_types.push(t);
  }
  let Some(dst_format) = parse_output_format(&args.dst_type) else {
    eprintln!("unknown dst type: {}", args.dst_type);
    return ExitCode::FAILURE;
  };

  let ast = match cranexpr_parser::parse_expr(&args.expr) {
    Ok(ast) => ast,
    Err(err) => {
      eprintln!("{err}");
      return ExitCode::FAILURE;
    }
  };

  let mut visitor = PropVisitor::new(src_types.len());
  for node in &ast {
    visitor.visit_expr(node);
  }
  let required_props: Vec<(usize, String)> = visitor.props.into_iter().collect();

  let compile = if args.disasm {
    compile_disasm
  } else {
    compile_clif
  };

  match compile(
    &ast,
    dst_format,
    &src_types,
    Some(BoundaryMode::Clamp),
    &required_props,
  ) {
    Ok(output) => {
      print!("{output}");
      ExitCode::SUCCESS
    }
    Err(err) => {
      eprintln!("{err}");
      ExitCode::FAILURE
    }
  }
}
