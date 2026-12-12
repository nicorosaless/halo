from scout.patch import gold_from_patch, is_source_path, parse_patch

MODIFY = """diff --git a/src/app.py b/src/app.py
index 111..222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -10,7 +10,7 @@ def f():
     a = 1
     b = 2
     c = 3
-    d = 4
+    d = 5
     e = 5
     f = 6
     g = 7
"""

INSERT = """diff --git a/src/lib.py b/src/lib.py
--- a/src/lib.py
+++ b/src/lib.py
@@ -20,6 +20,8 @@ class A:
     x = 1
     y = 2
     z = 3
+    w = 4
+    v = 5
     u = 6
     t = 7
     s = 8
"""

MIXED = """diff --git a/pkg/a.go b/pkg/a.go
--- a/pkg/a.go
+++ b/pkg/a.go
@@ -1,0 +2 @@
+import "fmt"
@@ -40,2 +41,0 @@
-old1
-old2
diff --git a/pkg/a_test.go b/pkg/a_test.go
--- a/pkg/a_test.go
+++ b/pkg/a_test.go
@@ -1 +1 @@
-x
+y
diff --git a/pkg/new.go b/pkg/new.go
new file mode 100644
--- /dev/null
+++ b/pkg/new.go
@@ -0,0 +1 @@
+package pkg
diff --git a/README.md b/README.md
--- a/README.md
+++ b/README.md
@@ -1 +1 @@
-a
+b
"""


def test_modified_line_is_gold():
    assert gold_from_patch(MODIFY) == [{"path": "src/app.py", "ranges": [[13, 13]]}]


def test_pure_insertion_anchors_neighbours():
    # Inserted between old lines 22 and 23: both neighbours are the gold.
    assert gold_from_patch(INSERT) == [{"path": "src/lib.py", "ranges": [[22, 23]]}]


def test_zero_context_insertion_and_deletion_and_filters():
    gold = gold_from_patch(MIXED)
    assert gold == [{"path": "pkg/a.go", "ranges": [[1, 2], [40, 41]]}]


def test_insertion_at_end_is_clipped_to_file_length():
    p = """diff --git a/m.py b/m.py
--- a/m.py
+++ b/m.py
@@ -5,0 +6,2 @@
+a
+b
"""
    assert gold_from_patch(p) == [{"path": "m.py", "ranges": [[5, 6]]}]
    assert gold_from_patch(p, nlines={"m.py": 5}) == [{"path": "m.py", "ranges": [[5, 5]]}]


DELETE = """diff --git a/pkg/old.go b/pkg/old.go
deleted file mode 100644
index 3333333..0000000
--- a/pkg/old.go
+++ /dev/null
@@ -1,3 +0,0 @@
-package pkg
-
-func Old() {}
diff --git a/pkg/old_test.go b/pkg/old_test.go
deleted file mode 100644
--- a/pkg/old_test.go
+++ /dev/null
@@ -1 +0,0 @@
-package pkg
"""


def test_parse_patch_reports_new_and_deleted():
    files = parse_patch(MIXED + DELETE)
    assert files["pkg/new.go"]["new"] is True and files["pkg/new.go"]["deleted"] is False
    assert files["pkg/a.go"]["new"] is False and files["pkg/a.go"]["deleted"] is False
    assert files["pkg/old.go"]["deleted"] is True and files["pkg/old.go"]["new"] is False
    assert files["pkg/old.go"]["lines"] == {1, 2, 3}


def test_deleted_source_file_is_file_gold_without_lines():
    gold = gold_from_patch(MIXED + DELETE)
    assert gold == [
        {"path": "pkg/a.go", "ranges": [[1, 2], [40, 41]]},
        {"path": "pkg/old.go", "ranges": [], "deleted": True},
    ]


def test_source_filter():
    assert is_source_path("src/pkg/core.py")
    assert is_source_path("lib/handler.ts")
    for p in [
        "ui/App.vue",
        "ui/A.svelte",
        "fast/core.pyx",
        "src/main.rs",
        "Sources/A.swift",
        "a/b.cpp",
        "lib/x.ex",
        "R/model.R",
        "src/Foo.kt",
    ]:
        assert is_source_path(p), p
    for p in [
        "tests/test_x.py",
        "pkg/x_test.go",
        "src/a.spec.ts",
        "docs/index.md",
        "setup.cfg",
        "pyproject.toml",
        "package.json",
        "CHANGELOG.md",
        ".github/workflows/ci.yml",
        "src/__tests__/a.js",
        "test/foo.rb",
        "spec/foo_spec.rb",
        "src/test/java/FooTest.java",
        "dist/PKGBUILD",
        "fix.patch",
        "app.conf",
        "nb.ipynb",
        "Caddyfile",
        "man/x.1",
        "OWNERS_ALIASES",
        "R/x.Rd",
        "bin/tool",
        "app/build.gradle.kts",
        "settings.gradle.kts",
        "src/FooTest.java",
        "src/FooTests.cs",
        "src/TestFoo.kt",
        "conftest.py",
        "pkg/conftest.py",
        "setup.py",
        ".eslintrc.js",
        "src/.prettierrc.cjs",
        "docs/conf.py",
        "examples/demo.py",
        "vendor/x/y.go",
        "test_utils.py",
        "lib/a_test.exs",
        "src/a.stories.tsx",
        "Tests/ATests.swift",
    ]:
        assert not is_source_path(p), p


def test_source_filter_has_no_name_prefix_rules():
    # Real fix files the old prefix rules dropped (review item 10).
    for p in [
        "pkg/context.go",
        "src/ContextMenu.tsx",
        "core/version.py",
        "src/changeset.go",
        "src/Latest.java",
        "src/i18n/index.ts",
        "app/news/views.py",
        "src/Contest.java",
        "lib/attest.py",
        "src/changes/apply.rb",
        "src/locales/index.ts",
        "src/readme_parser.py",
        "src/license.go",
        "src/Makefile.py",
    ]:
        assert is_source_path(p), p


def test_form_feed_inside_a_line_does_not_shift_numbering():
    p = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1,4 +1,4 @@\n a = 1\n \x0c\n b = 2\n-c = 3\n+c = 4\n"
    assert gold_from_patch(p) == [{"path": "m.py", "ranges": [[4, 4]]}]


def test_quoted_diff_header_is_its_own_file():
    p = (
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        'diff --git "a/src/caf\\303\\251 x.py" "b/src/caf\\303\\251 x.py"\n'
        '--- "a/src/caf\\303\\251 x.py"\n+++ "b/src/caf\\303\\251 x.py"\n@@ -3 +3 @@\n-old\n+new\n'
    )
    files = parse_patch(p)
    assert files["src/a.py"]["lines"] == {1}
    assert files["src/café x.py"]["lines"] == {3}
    from scout.data.validate_tasks import removed_lines

    assert removed_lines(p) == {"src/a.py": {1: "x"}, "src/café x.py": {3: "old"}}


def test_test_and_generated_files_are_not_gold():
    for p in [
        "src/tests.rs",
        "schemas/test.js",
        "pkg/thing_test.ts",
        "lib/a.test.go",
        "src/a.spec.py",
        "src/x_tests.rs",
        "lib/a_spec.ex",
        "spec/a.rb",
        "src/tests/a.rs",
        "api/zz_generated.deepcopy.go",
        "pb/replication.pb.go",
        "Properties/Resources.Designer.cs",
        "Obj/View.g.cs",
        "lib/m.g.dart",
        "src/generated/schema.d.ts",
        "proto/a_pb2.py",
        "proto/a_pb2_grpc.py",
        "web/app.min.js",
        "lib/model.freezed.dart",
        "src/__generated__/q.ts",
    ]:
        assert not is_source_path(p), p
    for p in [
        "grammar/Lang.g4",
        "api/v1/service.proto",
        "ui/Main.xaml",
        "web/style.css",
        "fw/main.ino",
        "shaders/blur.wgsl",
        "src/contest.rs",
        "src/latest_tests_helper.py",
        "src/generator.ts",
        "src/testing.py",
        "app/templates/index.html",
        "db/schema.sql",
        "src/attest.go",
    ]:
        assert is_source_path(p), p


def test_oversized_and_non_gold_files_are_neutral():
    patch = (
        "diff --git a/src/big.py b/src/big.py\n--- a/src/big.py\n+++ b/src/big.py\n@@ -3 +3 @@\n-x\n+y\n"
        "diff --git a/src/a.py b/src/a.py\n--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/tests/test_a.py b/tests/test_a.py\n--- a/tests/test_a.py\n+++ b/tests/test_a.py\n"
        "@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/src/new.py b/src/new.py\nnew file mode 100644\n--- /dev/null\n+++ b/src/new.py\n"
        "@@ -0,0 +1 @@\n+x\n"
    )
    from scout.patch import neutral_paths

    gold = gold_from_patch(patch, sizes={"src/big.py": 2_000_000, "src/a.py": 10})
    assert gold == [{"path": "src/a.py", "ranges": [[1, 1]]}]
    assert neutral_paths(patch, gold) == ["README.md", "src/big.py", "tests/test_a.py"]
