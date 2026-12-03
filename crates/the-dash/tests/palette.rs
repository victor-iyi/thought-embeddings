//! Every colour is legible in both themes and under three colour-vision simulations.
//!
//! `tokens.css` writes each colour token once as `--name: light-dark(#light, #dark);`. These tests read those lines,
//! so a colour changed in the stylesheet is checked as it ships. The 3D views' colormaps are read the same way from
//! `parts/gl/colormap.js`: viridis's polynomial and the diverging map's two ends, evaluated here as the page does.

use std::collections::BTreeMap;

/// The token stylesheet, as the binary embeds it.
const THEME: &str = include_str!("../assets/styles/tokens.css");

/// The colormap module, as the binary embeds it.
const COLORMAP: &str = include_str!("../assets/parts/gl/colormap.js");

/// Samples along a colormap for the lightness and separation checks.
const MAP_SAMPLES: usize = 64;

// A sequential map read by eye must climb in lightness: a dip makes a band look like a smaller value. The polynomial
// fit of viridis is allowed a wobble of a fraction of one L* unit, well under what an eye sees as a step.
/// How far, in CIELAB L*, a sequential map may step back between two samples.
const LIGHTNESS_SLACK: f64 = 0.3;

// The two ends of a map must stay apart under every simulation, or the map collapses to one colour for that reader.
/// The least CIEDE2000 distance between a colormap's two ends, under any simulation.
const LEAST_END_DISTANCE: f64 = 25.0;

/// The role tokens the visual language defines, each with a meaning on every page.
const ROLES: [&str; 7] = [
  "--role-model",
  "--role-held-out",
  "--role-chance",
  "--role-floor",
  "--role-caution",
  "--role-content",
  "--role-evaluation",
];

/// The surfaces every mark is drawn on: the page and the panels.
const SURFACES: [&str; 2] = ["--page", "--surface"];

/// WCAG 2.2's bar for graphical objects (success criterion 1.4.11): 3 to 1 against what is next to them.
const GRAPHIC_CONTRAST: f64 = 3.0;

/// WCAG 2.2's bar for text (success criterion 1.4.3): 4.5 to 1.
const TEXT_CONTRAST: f64 = 4.5;

// CIEDE2000 calls about 2.3 a just-noticeable difference side by side. A chart needs more than "noticeable" at a
// glance across a legend, so the bar is a little over three of those. The palette as it ships clears it with its
// closest pair at 7.82 in the light theme (series 2 against series 5 under deuteranopia) and 7.92 in the dark one
// (chance against series 8 under protanopia).
/// The least CIEDE2000 distance two colours that can share a chart may have, under any simulation.
const LEAST_DISTANCE: f64 = 7.5;

/// A theme: light or dark.
#[derive(Clone, Copy, Debug)]
enum Theme {
  /// The first value of `light-dark()`.
  Light,
  /// The second value.
  Dark,
}

/// An sRGB colour, each channel in [0, 1].
type Rgb = [f64; 3];

/// Every `--name: light-dark(#rrggbb, #rrggbb);` declaration of the stylesheet, by name.
fn tokens() -> BTreeMap<String, (Rgb, Rgb)> {
  let mut found = BTreeMap::new();

  for line in THEME.lines() {
    let line = line.trim();
    let Some((name, value)) = line.split_once(':') else {
      continue;
    };
    let Some(inner) = value
      .trim()
      .strip_prefix("light-dark(")
      .and_then(|rest| rest.strip_suffix(");"))
    else {
      continue;
    };
    let Some((light, dark)) = inner.split_once(',') else {
      continue;
    };

    if let (Some(light), Some(dark)) = (hex(light.trim()), hex(dark.trim())) {
      found.insert(name.trim().to_owned(), (light, dark));
    }
  }

  found
}

/// `#rrggbb` as a colour.
fn hex(text: &str) -> Option<Rgb> {
  let digits = text.strip_prefix('#')?;

  if digits.len() != 6 {
    return None;
  }

  let channel = |at: usize| {
    u8::from_str_radix(&digits[at..at + 2], 16)
      .ok()
      .map(|value| f64::from(value) / 255.0)
  };

  Some([channel(0)?, channel(2)?, channel(4)?])
}

/// One sRGB channel made linear.
fn linear(channel: f64) -> f64 {
  if channel <= 0.040_45 {
    channel / 12.92
  } else {
    ((channel + 0.055) / 1.055).powf(2.4)
  }
}

/// Relative luminance, as WCAG defines it.
fn luminance(rgb: Rgb) -> f64 {
  0.2126 * linear(rgb[0]) + 0.7152 * linear(rgb[1]) + 0.0722 * linear(rgb[2])
}

/// The WCAG contrast ratio of two colours.
fn contrast(a: Rgb, b: Rgb) -> f64 {
  let (a, b) = (luminance(a), luminance(b));

  (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// A colour-vision simulation: a matrix applied to linear RGB.
#[derive(Clone, Copy, Debug)]
enum Vision {
  /// Typical colour vision.
  Typical,
  /// No long-wavelength cones.
  Protanopia,
  /// No medium-wavelength cones.
  Deuteranopia,
  /// No short-wavelength cones.
  Tritanopia,
}

impl Vision {
  /// Every simulation, typical vision first.
  const ALL: [Self; 4] = [Self::Typical, Self::Protanopia, Self::Deuteranopia, Self::Tritanopia];

  // Machado, Oliveira and Fernandes (2009), "A physiologically-based model for simulation of color vision
  // deficiency", the matrices at severity 1.0.
  /// The simulation's matrix on linear RGB.
  fn matrix(self) -> [[f64; 3]; 3] {
    match self {
      Self::Typical => [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
      Self::Protanopia => [
        [0.152_286, 1.052_583, -0.204_868],
        [0.114_503, 0.786_281, 0.099_216],
        [-0.003_882, -0.048_116, 1.051_998],
      ],
      Self::Deuteranopia => [
        [0.367_322, 0.860_646, -0.227_968],
        [0.280_085, 0.672_501, 0.047_413],
        [-0.011_820, 0.042_940, 0.968_881],
      ],
      Self::Tritanopia => [
        [1.255_528, -0.076_749, -0.178_779],
        [-0.078_411, 0.930_809, 0.147_602],
        [0.004_733, 0.691_367, 0.303_900],
      ],
    }
  }

  /// `rgb` as this vision sees it, in linear RGB.
  fn see(self, rgb: Rgb) -> Rgb {
    let linear = rgb.map(linear);
    let matrix = self.matrix();

    matrix.map(|row| (row[0] * linear[0] + row[1] * linear[1] + row[2] * linear[2]).clamp(0.0, 1.0))
  }
}

/// Linear RGB in CIELAB under D65.
fn lab(linear: Rgb) -> [f64; 3] {
  let [red, green, blue] = linear;
  let compress = |t: f64| {
    if t > 216.0 / 24_389.0 {
      t.cbrt()
    } else {
      (24_389.0 / 27.0 * t + 16.0) / 116.0
    }
  };

  // CIE XYZ, each scaled by the D65 white point's, then compressed.
  let fx = compress((0.412_456_4 * red + 0.357_576_1 * green + 0.180_437_5 * blue) / 0.950_47);
  let fy = compress(0.212_672_9 * red + 0.715_152_2 * green + 0.072_175_0 * blue);
  let fz = compress((0.019_333_9 * red + 0.119_192_0 * green + 0.950_304_1 * blue) / 1.088_83);

  [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// The CIEDE2000 colour difference of two CIELAB colours (Sharma, Wu and Dalal, 2005).
fn ciede2000(one: [f64; 3], two: [f64; 3]) -> f64 {
  let [l1, a1, b1] = one;
  let [l2, a2, b2] = two;
  let c_mean = f64::midpoint(a1.hypot(b1), a2.hypot(b2));
  let g = 0.5 * (1.0 - (c_mean.powi(7) / (c_mean.powi(7) + 25_f64.powi(7))).sqrt());
  let (a1, a2) = ((1.0 + g) * a1, (1.0 + g) * a2);
  let (c1, c2) = (a1.hypot(b1), a2.hypot(b2));
  let hue = |a: f64, b: f64, c: f64| {
    if c == 0.0 {
      0.0
    } else {
      b.atan2(a).to_degrees().rem_euclid(360.0)
    }
  };
  let (h1, h2) = (hue(a1, b1, c1), hue(a2, b2, c2));

  let delta_l = l2 - l1;
  let delta_c = c2 - c1;
  let delta_h = if c1 * c2 == 0.0 {
    0.0
  } else if (h2 - h1).abs() <= 180.0 {
    h2 - h1
  } else if h2 - h1 > 180.0 {
    h2 - h1 - 360.0
  } else {
    h2 - h1 + 360.0
  };
  let delta_big_h = 2.0 * (c1 * c2).sqrt() * (delta_h / 2.0).to_radians().sin();

  let l_mean = f64::midpoint(l1, l2);
  let c_mean = f64::midpoint(c1, c2);
  let h_mean = if c1 * c2 == 0.0 {
    h1 + h2
  } else if (h1 - h2).abs() <= 180.0 {
    f64::midpoint(h1, h2)
  } else if h1 + h2 < 360.0 {
    (h1 + h2 + 360.0) / 2.0
  } else {
    (h1 + h2 - 360.0) / 2.0
  };

  let t = 1.0 - 0.17 * (h_mean - 30.0).to_radians().cos()
    + 0.24 * (2.0 * h_mean).to_radians().cos()
    + 0.32 * (3.0 * h_mean + 6.0).to_radians().cos()
    - 0.20 * (4.0 * h_mean - 63.0).to_radians().cos();
  let theta = 30.0 * (-((h_mean - 275.0) / 25.0).powi(2)).exp();
  let r_c = 2.0 * (c_mean.powi(7) / (c_mean.powi(7) + 25_f64.powi(7))).sqrt();
  let s_l = 1.0 + 0.015 * (l_mean - 50.0).powi(2) / (20.0 + (l_mean - 50.0).powi(2)).sqrt();
  let s_c = 1.0 + 0.045 * c_mean;
  let s_h = 1.0 + 0.015 * c_mean * t;
  let r_t = -(2.0 * theta).to_radians().sin() * r_c;

  ((delta_l / s_l).powi(2)
    + (delta_c / s_c).powi(2)
    + (delta_big_h / s_h).powi(2)
    + r_t * (delta_c / s_c) * (delta_big_h / s_h))
    .sqrt()
}

/// The distance of two colours as `vision` sees them.
fn distance(a: Rgb, b: Rgb, vision: Vision) -> f64 {
  ciede2000(lab(vision.see(a)), lab(vision.see(b)))
}

/// A token's value in `theme`.
fn value(tokens: &BTreeMap<String, (Rgb, Rgb)>, name: &str, theme: Theme) -> Rgb {
  let (light, dark) = tokens
    .get(name)
    .unwrap_or_else(|| panic!("tokens.css defines {name} as light-dark(#rrggbb, #rrggbb)"));

  match theme {
    Theme::Light => *light,
    Theme::Dark => *dark,
  }
}

/// The series tokens, in order.
fn series(tokens: &BTreeMap<String, (Rgb, Rgb)>) -> Vec<String> {
  let names: Vec<String> = (1..=8).map(|index| format!("--series-{index}")).collect();

  for name in &names {
    assert!(tokens.contains_key(name), "tokens.css defines {name}");
  }

  names
}

/// Every pair of tokens that can share a chart.
///
/// Every role with every other: a score bar and a run's page put the model's or the held-out colour, chance, the
/// floors, caution badges, Verdict's marks and content side by side. Every series with every other: Matrix and Compare
/// draw up to eight at once. Every series with chance and with the floor: Compare's curves carry those lines.
fn shared_pairs(series: &[String]) -> Vec<(String, String)> {
  let mut pairs = Vec::new();

  for (index, one) in ROLES.iter().enumerate() {
    for two in &ROLES[index + 1..] {
      pairs.push(((*one).to_owned(), (*two).to_owned()));
    }
  }

  for (index, one) in series.iter().enumerate() {
    for two in &series[index + 1..] {
      pairs.push((one.clone(), two.clone()));
    }

    for reference in ["--role-chance", "--role-floor"] {
      pairs.push((one.clone(), reference.to_owned()));
    }
  }

  pairs
}

#[test]
fn every_colour_is_legible_in_both_themes() {
  let tokens = tokens();
  let series = series(&tokens);
  let colours: Vec<String> = ROLES
    .iter()
    .map(|role| (*role).to_owned())
    .chain(series.iter().cloned())
    .collect();
  let pairs = shared_pairs(&series);
  let mut failures = Vec::new();
  let mut closest = Vec::new();

  for theme in [Theme::Light, Theme::Dark] {
    for name in &colours {
      for surface in SURFACES {
        let ratio = contrast(value(&tokens, name, theme), value(&tokens, surface, theme));

        if ratio < GRAPHIC_CONTRAST {
          failures.push(format!(
            "{theme:?}: {name} on {surface} is {ratio:.2} to 1, under {GRAPHIC_CONTRAST}"
          ));
        }
      }
    }

    let mut least = (f64::INFINITY, String::new());

    for (one, two) in &pairs {
      for vision in Vision::ALL {
        let gap = distance(value(&tokens, one, theme), value(&tokens, two, theme), vision);

        if gap < least.0 {
          least = (gap, format!("{one} and {two} under {vision:?}"));
        }

        if gap < LEAST_DISTANCE {
          failures.push(format!(
            "{theme:?}: {one} and {two} are {gap:.2} apart under {vision:?}, under {LEAST_DISTANCE}"
          ));
        }
      }
    }

    closest.push(format!("{theme:?}: closest pair {:.2} ({})", least.0, least.1));
  }

  println!("{}", closest.join("\n"));
  assert!(failures.is_empty(), "illegible colours:\n{}", failures.join("\n"));
}

#[test]
fn every_ramp_step_has_legible_ink() {
  let tokens = tokens();

  for theme in [Theme::Light, Theme::Dark] {
    for step in 1..=5 {
      let fill = value(&tokens, &format!("--ramp-{step}"), theme);
      let ink = value(&tokens, &format!("--ramp-ink-{step}"), theme);
      let ratio = contrast(fill, ink);

      assert!(
        ratio >= TEXT_CONTRAST,
        "{theme:?}: ramp step {step}'s ink reads at {ratio:.2} to 1, under {TEXT_CONTRAST}"
      );
    }
  }
}

#[test]
fn the_text_reads_on_both_surfaces() {
  let tokens = tokens();

  for theme in [Theme::Light, Theme::Dark] {
    for text in ["--text", "--text-muted"] {
      for surface in SURFACES {
        let ratio = contrast(value(&tokens, text, theme), value(&tokens, surface, theme));

        assert!(
          ratio >= TEXT_CONTRAST,
          "{theme:?}: {text} on {surface} reads at {ratio:.2} to 1, under {TEXT_CONTRAST}"
        );
      }
    }
  }
}

#[test]
fn the_measures_agree_with_their_references() {
  // Two pairs of Sharma, Wu and Dalal's published test data, given to four decimals.
  assert!((ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]) - 2.0425).abs() < 1e-4);
  assert!((ciede2000([50.0, 2.5, 0.0], [73.0, 25.0, -18.0]) - 27.1492).abs() < 1e-4);

  // Pure red and pure green are far apart to typical vision and close under deuteranopia: the simulation is wired
  // the right way round.
  let red = [1.0, 0.0, 0.0];
  let green = [0.0, 1.0, 0.0];

  assert!(distance(red, green, Vision::Deuteranopia) < distance(red, green, Vision::Typical) / 2.0);
  assert!(
    (contrast([1.0; 3], [0.0; 3]) - 21.0).abs() < 1e-9,
    "white on black is 21 to 1"
  );
}

/// The numbers of the JavaScript array literal `const NAME = [...];` in the colormap module, in order.
fn js_numbers(name: &str) -> Vec<f64> {
  let start = COLORMAP
    .find(&format!("const {name} = ["))
    .unwrap_or_else(|| panic!("colormap.js declares {name}"));
  let rest = &COLORMAP[start + name.len() + 9..];
  let end = rest.find("];").unwrap_or_else(|| panic!("{name} closes with `];`"));

  rest[..end]
    .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e'))
    .filter(|item| !item.is_empty())
    .map(|item| {
      item
        .parse()
        .unwrap_or_else(|_| panic!("{name} holds `{item}`, not a number"))
    })
    .collect()
}

/// A colour of three numbers from the colormap module.
fn js_colour(name: &str) -> Rgb {
  let numbers = js_numbers(name);

  assert_eq!(numbers.len(), 3, "{name} is [r, g, b]");

  [numbers[0], numbers[1], numbers[2]]
}

/// Viridis at `t`, as `viridis` in the colormap module evaluates its polynomial: each channel held to [0, 1].
fn viridis(coefficients: &[f64], t: f64) -> Rgb {
  assert_eq!(coefficients.len(), 21, "viridis is three polynomials of order six");

  std::array::from_fn(|channel| {
    coefficients[channel * 7..channel * 7 + 7]
      .iter()
      .rev()
      .fold(0.0, |sum, c| sum * t + c)
      .clamp(0.0, 1.0)
  })
}

/// The diverging map at `t`, as `diverging` in the colormap module blends: its middle the page's surface.
fn diverging(t: f64, centre: Rgb, cool: Rgb, warm: Rgb) -> Rgb {
  let x = t.clamp(0.0, 1.0) * 2.0 - 1.0;
  let end = if x < 0.0 { cool } else { warm };
  let w = x.abs().powf(0.8);

  std::array::from_fn(|i| centre[i] + (end[i] - centre[i]) * w)
}

/// `count` evenly spaced points of `[0, 1]`, both ends included.
fn samples(count: usize) -> impl Iterator<Item = f64> {
  let last = u32::try_from(count - 1).unwrap_or(u32::MAX);

  (0..=last).map(move |i| f64::from(i) / f64::from(last))
}

/// The steps back in lightness along `colours` as `vision` sees them, larger than [`LIGHTNESS_SLACK`].
fn lightness_dips(colours: &[Rgb], vision: Vision) -> Vec<String> {
  let lightness: Vec<f64> = colours.iter().map(|&rgb| lab(vision.see(rgb))[0]).collect();

  lightness
    .windows(2)
    .enumerate()
    .filter(|(_, pair)| pair[1] < pair[0] - LIGHTNESS_SLACK)
    .map(|(at, pair)| format!("{vision:?}: sample {at} L* {:.2} -> {:.2}", pair[0], pair[1]))
    .collect()
}

#[test]
fn the_sequential_colormap_climbs_in_lightness_for_every_reader() {
  let coefficients = js_numbers("VIRIDIS");
  let colours: Vec<Rgb> = samples(MAP_SAMPLES).map(|t| viridis(&coefficients, t)).collect();
  let mut failures = Vec::new();

  for vision in Vision::ALL {
    failures.extend(lightness_dips(&colours, vision));

    let ends = distance(colours[0], colours[MAP_SAMPLES - 1], vision);

    if ends < LEAST_END_DISTANCE {
      failures.push(format!(
        "{vision:?}: the ends are {ends:.2} apart, under {LEAST_END_DISTANCE}"
      ));
    }
  }

  assert!(failures.is_empty(), "viridis fails:\n{}", failures.join("\n"));
}

#[test]
fn the_diverging_colormap_fades_into_the_surface_from_two_ends_every_reader_tells_apart() {
  let tokens = tokens();
  let (cool, warm) = (js_colour("COOL"), js_colour("WARM"));
  let mut failures = Vec::new();

  for theme in [Theme::Light, Theme::Dark] {
    let centre = value(&tokens, "--surface", theme);
    // Each half read from its end to the middle: lightness must move one way only, toward the surface's.
    let half = |end: f64| -> Vec<Rgb> {
      samples(MAP_SAMPLES / 2)
        .map(|s| diverging(end + (0.5 - end) * s, centre, cool, warm))
        .collect()
    };

    for vision in Vision::ALL {
      for (side, colours) in [("cool", half(0.0)), ("warm", half(1.0))] {
        let toward_light = lab(vision.see(centre))[0] > lab(vision.see(colours[0]))[0];
        let ordered: Vec<Rgb> = if toward_light {
          colours
        } else {
          colours.into_iter().rev().collect()
        };

        failures.extend(
          lightness_dips(&ordered, vision)
            .into_iter()
            .map(|dip| format!("{theme:?} {side} half: {dip}")),
        );
      }

      let ends = distance(cool, warm, vision);

      if ends < LEAST_END_DISTANCE {
        failures.push(format!(
          "{vision:?}: the cool and warm ends are {ends:.2} apart, under {LEAST_END_DISTANCE}"
        ));
      }

      for (side, end) in [("cool", cool), ("warm", warm)] {
        let gap = distance(end, centre, vision);

        if gap < LEAST_END_DISTANCE {
          failures.push(format!(
            "{theme:?} {vision:?}: the {side} end is {gap:.2} from the surface, under {LEAST_END_DISTANCE}"
          ));
        }
      }
    }
  }

  assert!(failures.is_empty(), "the diverging map fails:\n{}", failures.join("\n"));
}
