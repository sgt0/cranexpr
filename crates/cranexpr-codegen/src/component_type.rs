use cranelift::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentType {
  U8,
  U16,
  F16,
  F32,
}

impl ComponentType {
  #[must_use]
  pub const fn bytes(self) -> usize {
    match self {
      Self::U8 => 1,
      Self::U16 | Self::F16 => 2,
      Self::F32 => 4,
    }
  }

  #[must_use]
  pub const fn peak_value(self) -> f32 {
    match self {
      Self::U8 => 255.0,
      Self::U16 => 65535.0,
      Self::F16 | Self::F32 => 1.0,
    }
  }
}

/// The format of output samples.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputFormat {
  component: ComponentType,
  peak: f32,
}

impl OutputFormat {
  /// Creates an integer format with the given bit depth.
  #[must_use]
  pub fn integer(bits: u8) -> Self {
    debug_assert!(
      (8..=16).contains(&bits),
      "unsupported integer bit depth: {bits}"
    );
    let component = if bits == 8 {
      ComponentType::U8
    } else {
      ComponentType::U16
    };
    #[allow(clippy::cast_precision_loss)]
    let peak = ((1u32 << bits) - 1) as f32;
    Self { component, peak }
  }

  /// The storage type of each sample.
  #[must_use]
  pub const fn component(self) -> ComponentType {
    self.component
  }

  /// The largest value of an integer sample, or `1.0` for float formats.
  #[must_use]
  pub const fn peak_value(self) -> f32 {
    self.peak
  }
}

impl From<ComponentType> for OutputFormat {
  /// Uses the full range of the storage type.
  fn from(component: ComponentType) -> Self {
    Self {
      component,
      peak: component.peak_value(),
    }
  }
}

impl From<ComponentType> for types::Type {
  fn from(value: ComponentType) -> Self {
    match value {
      ComponentType::U8 => types::I8,
      ComponentType::U16 => types::I16,
      ComponentType::F16 => types::F16,
      ComponentType::F32 => types::F32,
    }
  }
}

impl From<u8> for ComponentType {
  fn from(_: u8) -> Self {
    Self::U8
  }
}

impl From<u16> for ComponentType {
  fn from(_: u16) -> Self {
    Self::U16
  }
}

impl From<f32> for ComponentType {
  fn from(_: f32) -> Self {
    Self::F32
  }
}
