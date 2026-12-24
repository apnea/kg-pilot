# Stanford CoreNLP 4.6.0 server with the English models, built from Maven Central.
# The harness calls it for OpenIE triples (contract/README.md, section 7).
#
#   docker build -t kgp/corenlp:4.6.0 images/corenlp      # or: make images
#
# Every jar is one Maven Central artifact, pinned here by its sha256. The sha256
# values were taken from the downloaded files, and each file's sha1 was equal to the
# one Maven Central publishes (checksums.txt, next to this file). A changed artifact
# stops the build with "digest mismatch". Each URL is written out in full so that a
# line is a complete reference to its artifact.
#
# Java: CoreNLP 4.6.0 is compiled for Java 11 (all 3392 class files are version 55) and
# its release notes say "Java 11 is now required". Temurin 21 is an LTS that runs that
# bytecode. --chmod=644: without it an ADD from a URL leaves the file readable by root only.
#
# eclipse-temurin:21.0.11_10-jre-noble, pinned by its index digest
FROM eclipse-temurin:21.0.11_10-jre-noble@sha256:b251c6e60516a48d6511a33b9afc2f8b1a427e53a598b16c1f29390c9bf916bd

WORKDIR /opt/corenlp

# CoreNLP itself, and the English models (the `models` classifier jar).
ADD --checksum=sha256:277e42b16199e22e023d6b53335b2d633cecb740e0ebc9bedb9d36baf6db5431 --chmod=644 \
    https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/4.6.0/stanford-corenlp-4.6.0.jar ./
ADD --checksum=sha256:b3ff73020ea5b764bae94a3f4ff727e913df5c0ce998bf4506e9bb569a8b2e60 --chmod=644 \
    https://repo1.maven.org/maven2/edu/stanford/nlp/stanford-corenlp/4.6.0/stanford-corenlp-4.6.0-models.jar ./
ADD --checksum=sha256:937fb1b1a0859d88e76b5cf0b2ddc62d03198120fbf213b5cdf2d6c950abc995 --chmod=644 \
    https://repo1.maven.org/maven2/org/ejml/ejml-core/0.39/ejml-core-0.39.jar ./
ADD --checksum=sha256:28bb9c06901211de146d80ef4ef0299c5dae468a8f9d585d016c19479ed93ef2 --chmod=644 \
    https://repo1.maven.org/maven2/org/ejml/ejml-ddense/0.39/ejml-ddense-0.39.jar ./
ADD --checksum=sha256:7639609431b267091f81362c70897768a3b8193836206d344c08b2004934d2ef --chmod=644 \
    https://repo1.maven.org/maven2/org/ejml/ejml-simple/0.39/ejml-simple-0.39.jar ./
# The runtime dependencies: the same 16 jars the official distribution zip ships.
ADD --checksum=sha256:6443e10ba2e259fb821d9b6becf10db5316285fc30c53cec9d7b19a3877e7fdf --chmod=644 \
    https://repo1.maven.org/maven2/com/sun/istack/istack-commons-runtime/3.0.7/istack-commons-runtime-3.0.7.jar ./
ADD --checksum=sha256:4e1414edc1d6c7dc0747d187c94b451515ed340a9b735156daa91fcefc6aa1b0 --chmod=644 \
    https://repo1.maven.org/maven2/org/glassfish/jakarta.json/1.1.6/jakarta.json-1.1.6.jar ./
ADD --checksum=sha256:586e27706c21258f5882f43be06904f49b02db9ac54e345d393fe4a32494d127 --chmod=644 \
    https://repo1.maven.org/maven2/jakarta/servlet/jakarta.servlet-api/4.0.4/jakarta.servlet-api-4.0.4.jar ./
ADD --checksum=sha256:43fdef0b5b6ceb31b0424b208b930c74ab58fac2ceeb7b3f6fd3aeb8b5ca4393 --chmod=644 \
    https://repo1.maven.org/maven2/javax/activation/javax.activation-api/1.2.0/javax.activation-api-1.2.0.jar ./
ADD --checksum=sha256:56b9e9702753763007435162ea788055efcfefc86ab920f032c0411dc547b836 --chmod=644 \
    https://repo1.maven.org/maven2/javax/xml/bind/jaxb-api/2.4.0-b180830.0359/jaxb-api-2.4.0-b180830.0359.jar ./
ADD --checksum=sha256:4e4e4876368f5e1d088839a4ac37cfd419b6d1792518919116650a61a99f6a7a --chmod=644 \
    https://repo1.maven.org/maven2/com/sun/xml/bind/jaxb-impl/2.4.0-b180830.0438/jaxb-impl-2.4.0-b180830.0438.jar ./
ADD --checksum=sha256:1e2da6f9eb65f20a25d9a3186831ed2b3fb14f7a48e1ef8206135ee58cb143d3 --chmod=644 \
    https://repo1.maven.org/maven2/joda-time/joda-time/2.14.0/joda-time-2.14.0.jar ./
ADD --checksum=sha256:587a429686131844738f319d860d88c46882d2ab70650a7b8c34e12491cc57b9 --chmod=644 \
    https://repo1.maven.org/maven2/de/jollyday/jollyday/0.5.10/jollyday-0.5.10.jar ./
ADD --checksum=sha256:0aee9a77a4940d72932b0d0d9557793f872e66a03f598e473f45e7efecdccf99 --chmod=644 \
    https://repo1.maven.org/maven2/org/slf4j/slf4j-api/1.7.12/slf4j-api-1.7.12.jar ./
# slf4j-simple is not a declared dependency of CoreNLP. The official zip ships it,
# and without a binding SLF4J falls back to a no-op logger.
ADD --checksum=sha256:ff15e390d71e9852c296fb63986995609dc8c6681f9eff45ef65281a94649acd --chmod=644 \
    https://repo1.maven.org/maven2/org/slf4j/slf4j-simple/1.7.12/slf4j-simple-1.7.12.jar ./
ADD --checksum=sha256:8540247fad9e06baefa8fb45eb313802d019f485f14300e0f9d6b556ed88e753 --chmod=644 \
    https://repo1.maven.org/maven2/com/google/protobuf/protobuf-java/3.25.5/protobuf-java-3.25.5.jar ./
ADD --checksum=sha256:861ea99147f158214950955c82fd2ebc4d7b020c0422945a1086e0686cadb10d --chmod=644 \
    https://repo1.maven.org/maven2/org/threeten/threeten-extra/1.10.0/threeten-extra-1.10.0.jar ./
ADD --checksum=sha256:a14c97f9669a6798821024d6182b63ca3fdb1d2853a788f7f77288e066dad8ba --chmod=644 \
    https://repo1.maven.org/maven2/xom/xom/1.4.1/xom-1.4.1.jar ./

EXPOSE 9000

# -Xmx8g: the server page says 4 GB is a safe minimum and 8 GB is recommended.
# -preload: loads the OpenIE annotators at boot; /ready answers 200 once they are in.
# -annotators: what a request gets when it names no annotators of its own.
# -timeout 60000: the 15 s default is short for a request that carries a whole paper.
# -maxCharLength 0: lifts the 100 000-character limit on one request.
# -quiet: keeps sentence text out of the request log.
CMD ["java", "-Xmx8g", "-cp", "/opt/corenlp/*", "edu.stanford.nlp.pipeline.StanfordCoreNLPServer", \
     "-port", "9000", \
     "-timeout", "60000", \
     "-maxCharLength", "0", \
     "-preload", "tokenize,ssplit,pos,lemma,depparse,natlog,openie", \
     "-annotators", "tokenize,ssplit,pos,lemma,depparse,natlog,openie", \
     "-quiet"]
