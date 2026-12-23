import unittest,struct,wave,io
from pack27 import decode,validate
import numpy as np
class Read(unittest.TestCase):
    def test_legacy_length(self):
        dst=io.BytesIO()
        x=np.arange(10000,dtype='<i2')
        with wave.open(dst,'wb') as f:f.setparams((1,2,16000,len(x),'NONE',''));f.writeframes(x.tobytes())
        b=dst.getvalue()
        for diff in (8,12):
            v=decode(b[:4]+struct.pack('<I',len(b)-diff)+b[8:])
            np.testing.assert_array_equal(v,x/32768)
        with self.assertRaises(ValueError):decode(b[:-2])
    def test_skip_bad_phones(self):
        rows='abc_0 AH AH + 0 1\nabc_1 L 0 - 1 2'
        self.assertEqual(validate('abc',rows),[('AH','AH','+'),('L','0','-')])
        with self.assertRaises(ValueError):validate('def',rows)
        with self.assertRaises(ValueError):validate('abc',rows.replace('L 0 -','L 0 +'))
if __name__=='__main__':unittest.main()
