"""Use the next 330 shuffled, disjoint 48-word blocks per test book."""
from data7 import TEST, CACHE, tokens, words, chain, np, Path, lru_cache, Tiny, Large, states

def build(tag):
    model = Tiny() if tag == 's' else Large(True)
    @lru_cache(maxsize=100000)
    def encode(word):
        return model.encode(word)[1:]
    groups = []
    for book, old in zip(TEST, tokens(tag,'test'), strict=True):
        seq = words(book)
        order = np.arange(len(seq)//48)
        np.random.default_rng(71961+int(Path(book['path']).stem)).shuffle(order)
        assert len(set(order[:660])) == 660
        blocks = np.array([list(chain.from_iterable(map(encode, seq[i*48:i*48+48])))[:41]
                           for i in order[:660]], dtype=np.int32)
        np.testing.assert_array_equal(blocks[:330],old)
        groups.append(blocks[330:])
    x = np.stack(groups)
    contexts = np.concatenate([tokens(tag,g).reshape(-1,41) for g in ('fit','dev','select','test')] +
                              [x.reshape(-1,41)])
    assert len(np.unique(contexts[:,:40],axis=0)) == len(contexts)
    np.savez_compressed(CACHE/(tag+'-fresh8-tokens.npz'),x=x)
    states((tag,'fresh8'))

if __name__ == '__main__':
    for name in ('s','l'):
        build(name)
