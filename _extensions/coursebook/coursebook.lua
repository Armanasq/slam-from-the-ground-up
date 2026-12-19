function Image(image)
  if image.attributes.group == nil and not image.classes:includes("nolightbox") then
    image.attributes.group = "figures"
  end
  return image
end
