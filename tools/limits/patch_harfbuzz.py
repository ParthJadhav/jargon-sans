"""Makes HarfBuzz count its work. Run in harfbuzz/src."""
p='hb-ot-layout.cc'; t=open(p).read()
t=t.replace("template <typename Proxy>\ninline void hb_ot_map_t::apply (","HB_EXTERN long hb_meter[2][20000]; long hb_meter[2][20000];\ntemplate <typename Proxy>\ninline void hb_ot_map_t::apply (",1)
a="""	apply_string<Proxy> (&c,
			     proxy.accel.table->get_lookup (lookup_index),
			     *accel);
"""
assert a in t
t=t.replace(a,"	int before_ = buffer->max_ops;\n"+a+"	hb_meter[table_index][lookup_index] += before_ - buffer->max_ops;\n",1)
open(p,'w').write(t)
p='hb-buffer.cc'; t=open(p).read()
t=t.replace("void\nhb_buffer_t::enter ()","extern int hb_meter_free; int hb_meter_free = 0;\nextern int hb_meter_budget, hb_meter_used; int hb_meter_budget, hb_meter_used;\nvoid\nhb_buffer_t::enter ()",1)
t=t.replace("(unsigned) HB_BUFFER_MAX_OPS_MIN);\n  }\n}","(unsigned) HB_BUFFER_MAX_OPS_MIN);\n  }\n  hb_meter_budget = max_ops; if (hb_meter_free) max_ops = 0x1FFFFFFF;\n  hb_meter_used = max_ops;\n}",1)
t=t.replace("hb_buffer_t::leave ()\n{","hb_buffer_t::leave ()\n{\n  hb_meter_used -= max_ops;",1)
open(p,'w').write(t)
