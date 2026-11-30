document.addEventListener("DOMContentLoaded", function () {
    var bibtex = document.getElementById("bibtex");
    if (bibtex) {
        CodeMirror.fromTextArea(bibtex, {
            lineNumbers: false,
            lineWrapping: true,
            readOnly: true
        });
    }

    var thumbs = document.querySelectorAll(".thumb");
    Array.prototype.forEach.call(thumbs, function (t) {
        t.addEventListener("click", function () {
            Array.prototype.forEach.call(thumbs, function (o) {
                o.classList.toggle("active", o === t);
                document.getElementById(o.getAttribute("data-view"))
                    .classList.toggle("active", o === t);
            });
        });
    });
});
