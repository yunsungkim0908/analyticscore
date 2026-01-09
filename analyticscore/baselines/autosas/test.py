from gensim.models.doc2vec import Doc2Vec

doc2vec_model = Doc2Vec.load(
    "doc2vec_model/doc2vec_wiki_d300_n5_w8_mc50_t12_e10_dbow.model"
)


