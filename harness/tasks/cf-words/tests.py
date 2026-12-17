c = word_count('The cat. the CAT, the!')
assert c == {'the': 3, 'cat': 2}, c
assert word_count('') == {}
