local roman = { "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI", "XVII", "XVIII", "XIX", "XX" }

function Image(image)
  if image.attributes.group == nil and not image.classes:includes("nolightbox") then
    image.attributes.group = "figures"
  end
  return image
end

local function html_of(inlines)
  return pandoc.write(pandoc.Pandoc({ pandoc.Plain(inlines) }), "html"):gsub("%s+$", "")
end

local function escape(text)
  return (text:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local function project_path(path)
  return pandoc.path.normalize(pandoc.path.join({ quarto.project.directory, path }))
end

local function root_prefix()
  local from = pandoc.path.make_relative(pandoc.path.directory(pandoc.path.normalize(quarto.doc.input_file)), pandoc.path.normalize(quarto.project.directory))
  local prefix = ""
  for _, part in ipairs(pandoc.path.split(from)) do
    if part == ".." then error("coursebook: " .. quarto.doc.input_file .. " is outside the project") end
    if part ~= "." then prefix = prefix .. "../" end
  end
  return prefix
end

local function same_file(entry)
  return project_path(pandoc.utils.stringify(entry)) == pandoc.path.normalize(quarto.doc.input_file)
end

local function part_of(book)
  local index = 0
  for _, entry in ipairs(book.chapters or {}) do
    if pandoc.utils.type(entry) == "table" and entry.part ~= nil then
      index = index + 1
      for _, chapter in ipairs(entry.chapters or {}) do
        if same_file(chapter) then
          if not roman[index] then error("coursebook: more parts than numerals") end
          return "Part " .. roman[index] .. ", " .. html_of(pandoc.Inlines(entry.part))
        end
      end
    end
  end
  for _, entry in ipairs(book.appendices or {}) do
    if pandoc.utils.type(entry) == "table" and entry.part ~= nil then
      for _, chapter in ipairs(entry.chapters or {}) do
        if same_file(chapter) then return "Appendices" end
      end
    elseif same_file(entry) then
      return "Appendices"
    end
  end
  return nil
end

function Meta(meta)
  if not quarto.doc.is_format("html") or not meta.book then return nil end
  local book = meta.book
  if not book.title then error("coursebook: book.title is missing from the project metadata") end
  local links = {}
  local settings = meta.coursebook
  if settings and settings.roadmap then
    local relative = pandoc.utils.stringify(settings.roadmap)
    local path = pandoc.path.normalize(pandoc.path.join({ pandoc.path.directory(quarto.doc.input_file), relative }))
    local file = io.open(path, "r")
    if not file then error("coursebook: coursebook.roadmap names " .. relative .. ", which does not exist") end
    file:close()
    if path ~= pandoc.path.normalize(quarto.doc.input_file) then table.insert(links, '<a href="' .. escape(relative:gsub("%.qmd$", ".html")) .. '">Road map</a>') end
  end
  local part = part_of(book)
  local repo = book["repo-url"] and (' data-repo="' .. escape(pandoc.utils.stringify(book["repo-url"])) .. '"') or ""
  local head = '<header class="cb-head"' .. repo .. '><a class="cb-head-title" href="' .. escape(root_prefix() .. "index.html") .. '">' .. html_of(pandoc.Inlines(book.title)) .. "</a>"
    .. (part and ('<span class="cb-head-part">' .. part .. "</span>") or "")
    .. '<nav class="cb-head-nav" aria-label="Course">' .. table.concat(links) .. '<span class="cb-head-tools"></span></nav></header>'
  quarto.doc.include_text("before-body", head)
  return nil
end
