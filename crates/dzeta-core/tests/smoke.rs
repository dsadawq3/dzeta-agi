//! Port of `tests/smoke.cpp`: the field trains on two short lines and
//! generates a non-empty continuation.

use dzeta_core::Field;

#[test]
fn smoke() {
    let mut field = Field::new(1024, 64, 0);
    field.learn("def hello name return name");
    field.learn("safe local intelligence should be inspectable");

    let generated = field.forward("def", 4);
    assert!(field.size() > 0, "field stayed empty");
    assert!(!generated.is_empty(), "forward returned nothing");
}
