"""Makes HarfRust say what every lookup costs while a font loads. Run in the crate."""
p='src/ot/lookup/mod.rs'; t=open(p).read()
a="""        build::build_lookup(tables, is_subst, index, budget)
    })
    .ok()"""
assert a in t
t=t.replace(a,"""        let before = budget.remaining();
        let r = build::build_lookup(tables, is_subst, index, budget);
        let after = budget.remaining();
        if std::env::var("HRX").is_ok() { eprintln!("lookup {} subst {} work {} bytes {} left {:?} {}", index, is_subst, before.0-after.0, before.1-after.1, after, match &r { Ok(_) => "ok", Err(e) => if *e==build::BuildError::Exhausted {"EXHAUSTED"} else {"INVALID"} }); }
        r
    })
    .ok()""",1)
open(p,'w').write(t)
p='src/budget.rs'; t=open(p).read()
t=t.replace("    #[cfg(test)]\n    pub fn remaining","    pub fn remaining",1); open(p,'w').write(t)
p='src/lib.rs'; t=open(p).read()
if 'extern crate std' not in t: t=t.replace("extern crate alloc;","extern crate alloc;\nextern crate std;",1)
open(p,'w').write(t)
